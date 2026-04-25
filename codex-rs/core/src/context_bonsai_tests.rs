use super::*;
use codex_context_bonsai::GuardError;
use codex_protocol::models::ContentItem;
use codex_protocol::models::FunctionCallOutputBody;
use codex_protocol::models::FunctionCallOutputPayload;
use codex_protocol::models::GhostCommit;
use codex_protocol::models::LocalShellAction;
use codex_protocol::models::LocalShellExecAction;
use codex_protocol::models::LocalShellStatus;
use codex_protocol::models::ReasoningItemContent;
use codex_protocol::models::ReasoningItemReasoningSummary;
use codex_protocol::models::ResponseItem;
use codex_protocol::models::WebSearchAction;
use codex_protocol::protocol::RolloutItem;

fn user_message(id: &str, text: &str) -> ResponseItem {
    ResponseItem::Message {
        id: Some(id.to_string()),
        role: "user".to_string(),
        content: vec![ContentItem::InputText {
            text: text.to_string(),
        }],
        end_turn: None,
        phase: None,
    }
}

fn assistant_message(id: &str, text: &str) -> ResponseItem {
    ResponseItem::Message {
        id: Some(id.to_string()),
        role: "assistant".to_string(),
        content: vec![ContentItem::OutputText {
            text: text.to_string(),
        }],
        end_turn: None,
        phase: None,
    }
}

fn sample_args() -> PruneArgs {
    PruneArgs {
        from_pattern: "hello".into(),
        to_pattern: "goodbye".into(),
        summary: "archived greeting exchange".into(),
        index_terms: vec!["greeting".into(), "intro".into()],
        reason: Some("older completed block".into()),
    }
}

#[test]
fn build_prune_install_replaces_range_with_placeholder() {
    let history = vec![
        user_message("m1", "hello, world"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
        user_message("m5", "after"),
    ];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();

    // Anchor ids are derived from content so they survive resume
    // even though `ResponseItem::Message.id` is not serialized.
    assert!(
        install.anchor_id.starts_with("bonsai-anchor-"),
        "expected content-hashed anchor, got {}",
        install.anchor_id
    );
    assert!(
        install.range_end_id.starts_with("bonsai-anchor-"),
        "expected content-hashed range_end_id, got {}",
        install.range_end_id
    );
    // 5 original items - 4 archived + 1 placeholder = 2
    assert_eq!(install.replacement_history.len(), 2);

    // The first remaining item is the placeholder.
    let first = &install.replacement_history[0];
    match first {
        ResponseItem::Message { content, .. } => {
            let text = match &content[0] {
                ContentItem::OutputText { text } => text.clone(),
                other => panic!("unexpected content item: {other:?}"),
            };
            let expected_prefix =
                format!("[PRUNED: {} to {}]", install.anchor_id, install.range_end_id);
            assert!(
                text.starts_with(&expected_prefix),
                "expected prefix {expected_prefix}, got {text}"
            );
            assert!(text.contains("archived greeting exchange"));
            assert!(text.contains("Index: greeting, intro"));
        }
        other => panic!("placeholder was not a Message: {other:?}"),
    }

    // The tail ("after") should be preserved verbatim.
    assert!(matches!(
        install.replacement_history[1],
        ResponseItem::Message { ref id, .. } if id.as_deref() == Some("m5")
    ));

    // The compacted item must carry both replacement history and
    // the bonsai archive payload.
    assert!(install.compacted_item.replacement_history.is_some());
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("bonsai archive present");
    assert_eq!(payload.meta.anchor_id, install.anchor_id);
    assert_eq!(payload.meta.range_end_id, install.range_end_id);
    assert_eq!(payload.archived_history.len(), 4);
    assert_eq!(payload.meta.reason.as_deref(), Some("older completed block"));
}

#[test]
fn build_prune_install_rejects_empty_summary() {
    let history = vec![user_message("m1", "hello"), user_message("m2", "goodbye")];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        summary: "   ".into(),
        ..sample_args()
    };
    let err = build_prune_install(&history, &flags, args).unwrap_err();
    assert_eq!(err, GuardError::EmptySummary);
}

#[test]
fn build_prune_install_rejects_ambiguous_pattern() {
    let history = vec![
        user_message("m1", "deploy cache"),
        user_message("m2", "deploy migration"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "deploy".into(),
        to_pattern: "migration".into(),
        ..sample_args()
    };
    let err = build_prune_install(&history, &flags, args).unwrap_err();
    assert!(matches!(err, GuardError::Ambiguous { which: "from", count: 2 }));
}

#[test]
fn build_prune_install_rejects_inverted_range() {
    let history = vec![
        user_message("m1", "hello"),
        user_message("m2", "goodbye"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "goodbye".into(),
        to_pattern: "hello".into(),
        ..sample_args()
    };
    let err = build_prune_install(&history, &flags, args).unwrap_err();
    assert_eq!(err, GuardError::InvertedRange);
}

#[test]
fn build_retrieve_install_restores_archived_range() {
    let history = vec![
        user_message("m1", "hello, world"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
        user_message("m5", "after"),
    ];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();

    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("bonsai archive present");
    let restored = build_retrieve_install(&install.replacement_history, payload, false).unwrap();
    assert_eq!(restored.len(), history.len());
    for (orig, back) in history.iter().zip(restored.iter()) {
        assert_eq!(orig, back);
    }
}

#[test]
fn build_retrieve_install_errors_when_placeholder_missing() {
    let history = vec![user_message("m1", "hello"), assistant_message("m2", "goodbye")];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();
    let payload = install.compacted_item.bonsai_archive.as_ref().unwrap().clone();

    // Restore operates against a history that no longer contains
    // the placeholder (simulates a second retrieve after the
    // first already cleared it).
    let live = vec![user_message("orphan", "unrelated")];
    let err = build_retrieve_install(&live, &payload, false).unwrap_err();
    assert!(matches!(err, RetrieveError::Missing { .. }));
}

#[test]
fn build_retrieve_install_honors_same_step_guard() {
    let history = vec![user_message("m1", "hello"), assistant_message("m2", "goodbye")];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();
    let payload = install.compacted_item.bonsai_archive.as_ref().unwrap().clone();
    let err = build_retrieve_install(&install.replacement_history, &payload, true).unwrap_err();
    assert_eq!(
        err,
        RetrieveError::Guard(GuardError::SameStepRetrieve)
    );
}

#[test]
fn find_archive_by_anchor_returns_matching_payload() {
    let history = vec![user_message("m1", "hello"), assistant_message("m2", "goodbye")];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();
    let anchor = install.anchor_id.clone();
    let expected_end = install.range_end_id.clone();
    let compactions = vec![install.compacted_item];
    let found = find_archive_by_anchor(&compactions, &anchor).expect("found");
    assert_eq!(found.meta.range_end_id, expected_end);

    assert!(find_archive_by_anchor(&compactions, "unknown").is_none());
}

#[test]
fn default_item_id_hashes_message_content_because_id_is_not_persisted() {
    // `ResponseItem::Message.id` has `#[serde(default, skip_serializing)]`
    // so even a populated `Some(..)` is dropped by the rollout. Anchor
    // ids must therefore be derived from content, never from the
    // runtime-only id field. Both branches below fall through to the
    // stable hashed strategy.
    let with_runtime_id = user_message("custom", "x");
    let computed = default_item_id(&with_runtime_id, 5);
    assert!(
        computed.starts_with("bonsai-anchor-"),
        "expected content-hashed anchor, got {computed}"
    );

    let without_id = ResponseItem::Message {
        id: None,
        role: "user".into(),
        content: vec![ContentItem::InputText { text: "y".into() }],
        end_turn: None,
        phase: None,
    };
    let fallback = default_item_id(&without_id, 3);
    assert!(
        fallback.starts_with("bonsai-anchor-"),
        "expected content-hashed anchor, got {fallback}"
    );
}

#[test]
fn default_item_id_is_stable_across_rollout_round_trip() {
    // The canonical retrieve-by-anchor contract requires anchor
    // ids to survive resume. After serde round-trip the runtime
    // `id` field is gone but the hashed id must still match the
    // pre-serialization result.
    let history = vec![
        user_message("m1", "hello, world"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
    ];
    let before: Vec<String> = history
        .iter()
        .enumerate()
        .map(|(i, item)| default_item_id(item, i))
        .collect();

    let serialized = serde_json::to_string(&history).expect("serialize history");
    let restored: Vec<ResponseItem> =
        serde_json::from_str(&serialized).expect("deserialize history");
    let after: Vec<String> = restored
        .iter()
        .enumerate()
        .map(|(i, item)| default_item_id(item, i))
        .collect();

    assert_eq!(before, after);
    for id in &before {
        assert!(
            id.starts_with("bonsai-anchor-"),
            "expected content-hashed anchor, got {id}"
        );
    }
}

#[test]
fn prune_install_anchor_survives_compacted_item_round_trip() {
    // End-to-end check that the anchor id persisted into the
    // `CompactedItem` remains meaningful after serialization. If
    // `default_item_id` reintroduced `idx-*` or depended on the
    // runtime `id` field, this round-trip would shift.
    let history = vec![
        user_message("m1", "hello, world"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
        user_message("m5", "after"),
    ];
    let flags = vec![false; history.len()];
    let install = build_prune_install(&history, &flags, sample_args()).unwrap();
    let item = install.compacted_item.clone();

    let rollout = RolloutItem::Compacted(item);
    let serialized = serde_json::to_string(&rollout).expect("serialize rollout item");
    let deserialized: RolloutItem = serde_json::from_str(&serialized).expect("deserialize");
    let RolloutItem::Compacted(round_tripped) = deserialized else {
        panic!("expected Compacted variant");
    };
    let payload = round_tripped
        .bonsai_archive
        .as_ref()
        .expect("archive present after round trip");
    assert_eq!(payload.meta.anchor_id, install.anchor_id);
    assert_eq!(payload.meta.range_end_id, install.range_end_id);
}

#[test]
fn extract_text_returns_reasoning_content_for_matching() {
    let item = ResponseItem::Reasoning {
        id: String::new(),
        summary: vec![ReasoningItemReasoningSummary::SummaryText {
            text: "planning the refactor".to_string(),
        }],
        content: Some(vec![ReasoningItemContent::ReasoningText {
            text: "weighing the trade-offs".to_string(),
        }]),
        encrypted_content: None,
    };
    let flags = [false];
    let text = extract_text(&item);
    let projections = [project_message_for_matching(
        &item,
        "reasoning-1",
        text.as_str(),
        false,
        false,
    )];
    assert_eq!(projections[0].text, "weighing the trade-offs");
    let _ = flags;
}

#[test]
fn build_prune_install_matches_reasoning_content_in_patterns() {
    let history = vec![
        user_message("m1", "hello there"),
        ResponseItem::Reasoning {
            id: String::new(),
            summary: Vec::new(),
            content: Some(vec![ReasoningItemContent::ReasoningText {
                text: "bonsai-needle planning".to_string(),
            }]),
            encrypted_content: None,
        },
        assistant_message("m2", "done"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "hello".into(),
        to_pattern: "bonsai-needle".into(),
        ..sample_args()
    };
    let install = build_prune_install(&history, &flags, args).expect("reasoning matchable");
    // The archived range must span the reasoning row.
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("archive");
    assert_eq!(payload.archived_history.len(), 2);
    assert!(matches!(
        payload.archived_history[1],
        ResponseItem::Reasoning { .. }
    ));
}

fn function_call(call_id: &str, name: &str, args_json: &str) -> ResponseItem {
    ResponseItem::FunctionCall {
        id: None,
        name: name.to_string(),
        namespace: None,
        arguments: args_json.to_string(),
        call_id: call_id.to_string(),
    }
}

fn function_call_output(call_id: &str, text: &str) -> ResponseItem {
    ResponseItem::FunctionCallOutput {
        call_id: call_id.to_string(),
        output: FunctionCallOutputPayload {
            body: codex_protocol::models::FunctionCallOutputBody::Text(text.to_string()),
            success: Some(true),
        },
    }
}

#[test]
fn build_prune_install_passes_when_tool_call_pair_is_complete_in_range() {
    let history = vec![
        user_message("m1", "start work"),
        function_call("call-a", "shell", r#"{"cmd":"ls"}"#),
        function_call_output("call-a", "entries"),
        assistant_message("m4", "end work"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "start work".into(),
        to_pattern: "end work".into(),
        ..sample_args()
    };
    // Complete pair + message boundaries should prune cleanly.
    let install =
        build_prune_install(&history, &flags, args).expect("complete pair must not flag malformed");
    assert_eq!(install.replacement_history.len(), 1);
}

#[test]
fn build_prune_install_rejects_range_ending_mid_pair() {
    // `start work` … `call-a call` is inside the range; its
    // `FunctionCallOutput` sits after the range end, so the
    // prune would strand the output.
    let history = vec![
        user_message("m1", "start work"),
        function_call("call-a", "shell", r#"{"cmd":"ls"}"#),
        function_call_output("call-a", "entries"),
        assistant_message("m4", "end work"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "start work".into(),
        to_pattern: r#""cmd":"ls""#.into(),
        ..sample_args()
    };
    let err = build_prune_install(&history, &flags, args).unwrap_err();
    assert_eq!(err, GuardError::MalformedRange);
}

#[test]
fn build_prune_install_rejects_range_starting_mid_pair() {
    // The `FunctionCall` with matching output lives outside the
    // range on the low side, while a second orphan call sits
    // inside the range — pruning would leave a dangling call
    // whose output is outside the archived window.
    let history = vec![
        user_message("m1", "first"),
        function_call("call-a", "shell", r#"{"cmd":"ls"}"#),
        function_call_output("call-a", "entries"),
        function_call("call-b", "shell", r#"{"cmd":"inside-range"}"#),
        assistant_message("m2", "done"),
        function_call_output("call-b", "end-result"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: r#""cmd":"inside-range""#.into(),
        to_pattern: "done".into(),
        ..sample_args()
    };
    let err = build_prune_install(&history, &flags, args).unwrap_err();
    assert_eq!(err, GuardError::MalformedRange);
}

#[test]
fn build_prune_install_returns_internal_error_on_flags_length_mismatch() {
    // Previously this path used `assert_eq!` and panicked; the
    // production path must surface a deterministic error instead.
    let history = vec![user_message("m1", "hello"), user_message("m2", "goodbye")];
    let flags = vec![false]; // intentionally mismatched
    let err = build_prune_install(&history, &flags, sample_args()).unwrap_err();
    assert!(
        matches!(err, GuardError::Internal { .. }),
        "expected Internal error, got {err:?}"
    );
}

// --- Pattern Matching Contract: extract_text per-variant coverage ---

#[test]
fn extract_text_includes_function_call_name_and_arguments() {
    // Spec: tool-call name AND input MUST both be reachable by
    // pattern. This is the core regression guard for CO1.
    let item = ResponseItem::FunctionCall {
        id: None,
        name: "context-bonsai-prune".to_string(),
        namespace: None,
        arguments: r#"{"from_pattern":"X"}"#.to_string(),
        call_id: "call-1".to_string(),
    };
    let projected = extract_text(&item);
    assert!(
        projected.contains("context-bonsai-prune"),
        "expected name to appear in projection, got {projected:?}"
    );
    assert!(
        projected.contains("from_pattern"),
        "expected arguments to appear in projection, got {projected:?}"
    );
}

#[test]
fn extract_text_includes_function_call_output_body() {
    // Spec: tool-call output body MUST be reachable.
    let item = ResponseItem::FunctionCallOutput {
        call_id: "call-1".to_string(),
        output: FunctionCallOutputPayload {
            body: FunctionCallOutputBody::Text("compilation succeeded".to_string()),
            success: Some(true),
        },
    };
    let projected = extract_text(&item);
    assert!(
        projected.contains("compilation succeeded"),
        "expected output body to appear in projection, got {projected:?}"
    );
}

#[test]
fn extract_text_includes_custom_tool_call_name_and_input() {
    let item = ResponseItem::CustomToolCall {
        id: None,
        status: None,
        call_id: "call-1".to_string(),
        name: "freeform-shell".to_string(),
        input: r#"{"cmd":"ls"}"#.to_string(),
    };
    let projected = extract_text(&item);
    assert!(projected.contains("freeform-shell"));
    assert!(projected.contains("\"cmd\":\"ls\""));
}

#[test]
fn extract_text_includes_custom_tool_call_output_name_and_body() {
    let item = ResponseItem::CustomToolCallOutput {
        call_id: "call-1".to_string(),
        name: Some("freeform-shell".to_string()),
        output: FunctionCallOutputPayload {
            body: FunctionCallOutputBody::Text("custom output text".to_string()),
            success: Some(true),
        },
    };
    let projected = extract_text(&item);
    assert!(projected.contains("freeform-shell"));
    assert!(projected.contains("custom output text"));
}

#[test]
fn extract_text_includes_tool_search_call_execution_and_arguments() {
    let item = ResponseItem::ToolSearchCall {
        id: None,
        call_id: Some("call-1".to_string()),
        status: None,
        execution: "exec-grep".to_string(),
        arguments: serde_json::json!({"pattern": "needle"}),
    };
    let projected = extract_text(&item);
    assert!(projected.contains("exec-grep"));
    assert!(projected.contains("needle"));
}

#[test]
fn extract_text_includes_tool_search_output_status_and_tools() {
    let item = ResponseItem::ToolSearchOutput {
        call_id: Some("call-1".to_string()),
        status: "completed".to_string(),
        execution: "exec-grep".to_string(),
        tools: vec![serde_json::json!({"name": "bonsai-tool"})],
    };
    let projected = extract_text(&item);
    assert!(projected.contains("exec-grep"));
    assert!(projected.contains("completed"));
    assert!(projected.contains("bonsai-tool"));
}

#[test]
fn extract_text_includes_local_shell_call_command_and_cwd() {
    let item = ResponseItem::LocalShellCall {
        id: None,
        call_id: Some("call-1".to_string()),
        status: LocalShellStatus::Completed,
        action: LocalShellAction::Exec(LocalShellExecAction {
            command: vec!["ls".to_string(), "-la".to_string()],
            timeout_ms: None,
            working_directory: Some("/tmp/work".to_string()),
            env: None,
            user: None,
        }),
    };
    let projected = extract_text(&item);
    assert!(projected.contains("ls -la"));
    assert!(projected.contains("/tmp/work"));
}

#[test]
fn extract_text_includes_web_search_call_query() {
    let item = ResponseItem::WebSearchCall {
        id: None,
        status: None,
        action: Some(WebSearchAction::Search {
            query: Some("rust async runtime".to_string()),
            queries: Some(vec!["tokio".to_string(), "async-std".to_string()]),
        }),
    };
    let projected = extract_text(&item);
    assert!(projected.contains("rust async runtime"));
    assert!(projected.contains("tokio|async-std"));
}

#[test]
fn extract_text_includes_image_generation_revised_prompt_and_result_len() {
    let item = ResponseItem::ImageGenerationCall {
        id: "ig_1".to_string(),
        status: "completed".to_string(),
        revised_prompt: Some("A gray tabby cat".to_string()),
        result: "base64payload".to_string(),
    };
    let projected = extract_text(&item);
    assert!(projected.contains("A gray tabby cat"));
    assert!(projected.contains("result_len:13"));
    // Raw result body MUST NOT bleed into matching surface.
    assert!(
        !projected.contains("base64payload"),
        "raw result body must not appear, got {projected:?}"
    );
}

#[test]
fn extract_text_empty_for_internal_variants() {
    // GhostSnapshot, Compaction, and Other are not model-visible
    // conversational content; their projection MUST stay empty.
    let ghost = ResponseItem::GhostSnapshot {
        ghost_commit: GhostCommit::new(
            "deadbeef".to_string(),
            None,
            Vec::new(),
            Vec::new(),
        ),
    };
    let compaction = ResponseItem::Compaction {
        encrypted_content: "blob".to_string(),
    };
    let other = ResponseItem::Other;
    assert_eq!(extract_text(&ghost), "");
    assert_eq!(extract_text(&compaction), "");
    assert_eq!(extract_text(&other), "");
}

#[test]
fn build_prune_install_matches_by_tool_name() {
    // End-to-end: tool name is now searchable via `tool:<name>`
    // because `extract_text` includes the FunctionCall name field.
    let history = vec![
        user_message("m1", "start work"),
        function_call("call-a", "shell", r#"{"cmd":"ls"}"#),
        function_call_output("call-a", "entries"),
        assistant_message("m4", "end work"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "tool:shell".into(),
        to_pattern: "end work".into(),
        ..sample_args()
    };
    let install = build_prune_install(&history, &flags, args)
        .expect("tool name must be reachable by `tool:<name>` pattern");
    // FunctionCall + FunctionCallOutput + assistant_message archived.
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("archive present");
    assert_eq!(payload.archived_history.len(), 3);
}

#[test]
fn build_prune_install_matches_by_tool_output_body() {
    // End-to-end: tool output body is searchable because
    // `extract_text` projects the `FunctionCallOutput` body.
    let history = vec![
        user_message("m1", "start work"),
        function_call("call-a", "shell", r#"{"cmd":"ls"}"#),
        function_call_output("call-a", "entries"),
        assistant_message("m4", "end work"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "start work".into(),
        to_pattern: "entries".into(),
        ..sample_args()
    };
    let install = build_prune_install(&history, &flags, args)
        .expect("output body must be reachable by substring");
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("archive present");
    // Archived: m1 + FunctionCall + FunctionCallOutput = 3 items.
    assert_eq!(payload.archived_history.len(), 3);
}

// --- Prune-wrapper predicate + end-to-end ambiguity-filter tests ---

fn custom_tool_call(call_id: &str, name: &str, input: &str) -> ResponseItem {
    ResponseItem::CustomToolCall {
        id: None,
        status: None,
        call_id: call_id.to_string(),
        name: name.to_string(),
        input: input.to_string(),
    }
}

#[test]
fn is_prune_wrapper_response_item_true_for_function_call_with_prune_name() {
    let item = function_call(
        "call-1",
        "context-bonsai-prune",
        r#"{"from_pattern":"older"}"#,
    );
    assert!(is_prune_wrapper_response_item(&item));
}

#[test]
fn is_prune_wrapper_response_item_true_for_custom_tool_call_with_prune_name() {
    let item = custom_tool_call(
        "call-1",
        "context-bonsai-prune",
        r#"{"from_pattern":"older"}"#,
    );
    assert!(is_prune_wrapper_response_item(&item));
}

#[test]
fn is_prune_wrapper_response_item_false_for_function_call_with_other_name() {
    let item = function_call("call-1", "shell", r#"{"cmd":"ls"}"#);
    assert!(!is_prune_wrapper_response_item(&item));
}

#[test]
fn is_prune_wrapper_response_item_false_for_custom_tool_call_with_other_name() {
    let item = custom_tool_call("call-1", "freeform-shell", r#"{"cmd":"ls"}"#);
    assert!(!is_prune_wrapper_response_item(&item));
}

#[test]
fn is_prune_wrapper_response_item_false_for_non_call_variants() {
    let msg = user_message("m1", "context-bonsai-prune mention in user text");
    assert!(!is_prune_wrapper_response_item(&msg));

    let assistant = assistant_message("m2", "I should call context-bonsai-prune next");
    assert!(!is_prune_wrapper_response_item(&assistant));

    let reasoning = ResponseItem::Reasoning {
        id: String::new(),
        summary: vec![ReasoningItemReasoningSummary::SummaryText {
            text: "reasoning text".to_string(),
        }],
        content: None,
        encrypted_content: None,
    };
    assert!(!is_prune_wrapper_response_item(&reasoning));

    let output = function_call_output("call-1", "any output text");
    assert!(!is_prune_wrapper_response_item(&output));

    let other = ResponseItem::Other;
    assert!(!is_prune_wrapper_response_item(&other));
}

#[test]
fn build_prune_install_filters_function_call_prune_wrapper_on_ambiguous_retry() {
    // Reproduces the production self-poisoning bug: a prior
    // failed `context-bonsai-prune` FunctionCall is in history
    // and its serialized arguments carry the same substring
    // ("older") as the real user message the model wants to
    // anchor on. Without the wrapper filter, `from_pattern: "older"`
    // would resolve to two matches and the retry would fail with
    // GuardError::Ambiguous. With the filter, the real user
    // message wins.
    let history = vec![
        user_message("m0", "intro"),
        function_call(
            "call-prior",
            "context-bonsai-prune",
            r#"{"from_pattern":"older","to_pattern":"goodbye now"}"#,
        ),
        function_call_output("call-prior", "error: from_pattern was ambiguous"),
        user_message("m1", "please prune the older block"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
        user_message("m5", "after"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "older".into(),
        to_pattern: "goodbye now".into(),
        ..sample_args()
    };
    let install = build_prune_install(&history, &flags, args)
        .expect("wrapper filter must let the real user message win");
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("archive present");
    // The archive must start at the real user message ("m1"),
    // NOT at the prior wrapper. The first archived row should
    // be a user Message, not a FunctionCall.
    assert!(
        matches!(
            payload.archived_history[0],
            ResponseItem::Message { ref role, .. } if role == "user"
        ),
        "expected real user message at archive start, got {:?}",
        payload.archived_history[0]
    );
}

#[test]
fn build_prune_install_filters_custom_tool_call_prune_wrapper_on_ambiguous_retry() {
    // Same scenario but the prior wrapper is a CustomToolCall
    // (covers the MCP-bridged dispatch path). The filter must
    // recognize both call shapes.
    let history = vec![
        user_message("m0", "intro"),
        custom_tool_call(
            "call-prior",
            "context-bonsai-prune",
            r#"{"from_pattern":"older","to_pattern":"goodbye now"}"#,
        ),
        ResponseItem::CustomToolCallOutput {
            call_id: "call-prior".to_string(),
            name: Some("context-bonsai-prune".to_string()),
            output: FunctionCallOutputPayload {
                body: FunctionCallOutputBody::Text("error: ambiguous".to_string()),
                success: Some(false),
            },
        },
        user_message("m1", "please prune the older block"),
        assistant_message("m2", "reply one"),
        user_message("m3", "reply two"),
        assistant_message("m4", "goodbye now"),
        user_message("m5", "after"),
    ];
    let flags = vec![false; history.len()];
    let args = PruneArgs {
        from_pattern: "older".into(),
        to_pattern: "goodbye now".into(),
        ..sample_args()
    };
    let install = build_prune_install(&history, &flags, args)
        .expect("wrapper filter must let the real user message win");
    let payload = install
        .compacted_item
        .bonsai_archive
        .as_ref()
        .expect("archive present");
    assert!(
        matches!(
            payload.archived_history[0],
            ResponseItem::Message { ref role, .. } if role == "user"
        ),
        "expected real user message at archive start, got {:?}",
        payload.archived_history[0]
    );
}
