use super::*;
use codex_context_bonsai::GuardError;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;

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

    assert_eq!(install.anchor_id, "m1");
    assert_eq!(install.range_end_id, "m4");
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
            assert!(text.starts_with("[PRUNED: m1 to m4]"));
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
    assert_eq!(payload.meta.anchor_id, "m1");
    assert_eq!(payload.meta.range_end_id, "m4");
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
    let compactions = vec![install.compacted_item];
    let found = find_archive_by_anchor(&compactions, "m1").expect("found");
    assert_eq!(found.meta.range_end_id, "m2");

    assert!(find_archive_by_anchor(&compactions, "unknown").is_none());
}

#[test]
fn default_item_id_prefers_own_id_then_index() {
    let with_id = user_message("custom", "x");
    assert_eq!(default_item_id(&with_id, 5), "custom");

    let without_id = ResponseItem::Message {
        id: None,
        role: "user".into(),
        content: vec![ContentItem::InputText { text: "y".into() }],
        end_turn: None,
        phase: None,
    };
    assert_eq!(default_item_id(&without_id, 3), "idx-3");
}
