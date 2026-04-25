//! Context Bonsai wrapper module.
//!
//! This module is the thin seam between the host-neutral
//! `codex-context-bonsai` side crate and the Codex core
//! replacement-history machinery. Its responsibilities are:
//!
//! 1. Project Codex [`ResponseItem`]s into the side crate's
//!    [`MessageForMatching`] projection so pattern resolution
//!    and guards can operate without any Codex-specific types.
//! 2. Build the replacement history plus [`CompactedItem`] that
//!    `Session::replace_compacted_history` will install
//!    atomically when a prune succeeds.
//! 3. Reverse the transformation on retrieve so the archived
//!    range is restored verbatim from the persisted
//!    [`BonsaiArchivePayload`].
//!
//! All of this is pure, synchronous logic that takes and returns
//! values. The async session glue calls these helpers from the
//! tool handlers and from rollout reconstruction.

use std::collections::HashSet;

use codex_context_bonsai::BonsaiArchiveMeta;
use codex_context_bonsai::GuardError;
use codex_context_bonsai::MessageForMatching;
use codex_context_bonsai::PRUNE_TOOL_NAME;
use codex_context_bonsai::PlaceholderFields;
use codex_context_bonsai::render_placeholder;
use codex_context_bonsai::resolve_pattern;
use codex_context_bonsai::validate_index_terms;
use codex_context_bonsai::validate_range;
use codex_context_bonsai::validate_summary;
use codex_protocol::models::ContentItem;
use codex_protocol::models::LocalShellAction;
use codex_protocol::models::LocalShellExecAction;
use codex_protocol::models::ReasoningItemContent;
use codex_protocol::models::ReasoningItemReasoningSummary;
use codex_protocol::models::ResponseItem;
use codex_protocol::models::WebSearchAction;
use codex_protocol::protocol::BonsaiArchivePayload;
use codex_protocol::protocol::CompactedItem;

/// Prefix for anchor ids synthesized from a stable content hash
/// when the raw [`ResponseItem`] carries no host id. Emitted by
/// [`default_item_id`] and must remain stable across rollout
/// reconstruction so retrieve-by-anchor survives resume.
const BONSAI_ANCHOR_PREFIX: &str = "bonsai-anchor-";

/// Number of characters of item text to feed into the anchor
/// hash. Keeps the hash deterministic and cheap without
/// requiring the full content slice.
const ANCHOR_TEXT_HASH_WINDOW: usize = 128;

/// Input arguments to `context-bonsai-prune` as received from the
/// model. The wrapper converts these into guard-validated,
/// persisted state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PruneArgs {
    pub from_pattern: String,
    pub to_pattern: String,
    pub summary: String,
    pub index_terms: Vec<String>,
    pub reason: Option<String>,
}

/// Result of a successful prune. The caller installs
/// `replacement_history` via `Session::replace_compacted_history`
/// alongside the returned `compacted_item`.
#[derive(Debug, Clone)]
pub(crate) struct PruneInstall {
    /// The new live history, with the archived range replaced by
    /// a placeholder message.
    pub replacement_history: Vec<ResponseItem>,
    /// The rollout item that durably records both the placeholder
    /// text and the full archive payload.
    pub compacted_item: CompactedItem,
    /// The resolved `anchor_id` for the archive. Returned so the
    /// tool handler can surface it in its success output.
    pub anchor_id: String,
    /// The resolved `range_end_id` for the archive.
    pub range_end_id: String,
}

/// Returns true iff the supplied [`ResponseItem`] is a prior
/// `context-bonsai-prune` tool-use call (either the typed
/// `FunctionCall` route or the `CustomToolCall` route used when
/// MCP-bridged dispatch is in play). Used by
/// [`project_message_for_matching`] to populate
/// [`MessageForMatching::is_prune_wrapper`] so the side crate's
/// `resolve_pattern` ambiguity branch can filter prune wrappers
/// on retry without depending on `codex_protocol` types.
///
/// The side crate is intentionally host-neutral and does not
/// depend on `codex_protocol`; this predicate therefore lives in
/// the agent-repo wrapper module.
pub(crate) fn is_prune_wrapper_response_item(item: &ResponseItem) -> bool {
    match item {
        ResponseItem::FunctionCall { name, .. } => name == PRUNE_TOOL_NAME,
        ResponseItem::CustomToolCall { name, .. } => name == PRUNE_TOOL_NAME,
        _ => false,
    }
}

/// Compute a `MessageForMatching` projection for a single
/// [`ResponseItem`] and assign it a stable id. The caller should
/// map over the raw history slice and produce a stable id per
/// item — typically using the item's own id fields where
/// available, and falling back to a content-hashed stable id.
///
/// `malformed` is pre-computed by [`compute_malformed_flags`] so
/// this helper stays synchronous and cheap.
///
/// `text` is borrowed from a caller-owned buffer (typically a
/// `Vec<String>` produced by mapping [`extract_text`] over the
/// history) so the projector can return owned multi-field
/// representations without forcing every caller into an owned
/// `MessageForMatching` shape.
///
/// The `is_prune_wrapper` flag is populated inline via
/// [`is_prune_wrapper_response_item`] so the side crate's
/// `resolve_pattern` ambiguity branch can filter prior prune
/// tool-use rows when their projected text collides with a real
/// retry pattern.
pub(crate) fn project_message_for_matching<'a>(
    item: &'a ResponseItem,
    id: &'a str,
    text: &'a str,
    in_archive: bool,
    malformed: bool,
) -> MessageForMatching<'a> {
    MessageForMatching {
        id,
        text,
        in_archive,
        malformed,
        is_prune_wrapper: is_prune_wrapper_response_item(item),
    }
}

/// Extract an owned text projection for pattern matching.
///
/// Per the shared Context Bonsai Pattern Matching Contract, this
/// MUST emit non-empty searchable text for every `ResponseItem`
/// variant that represents a model-visible tool-call name, input,
/// or output. Variants that are not model-visible (internal
/// snapshots, host compaction marker, unknown serde catch-all)
/// project to the empty string with a comment explaining why.
///
/// The function returns `String` (owned) because several variants
/// must compose multi-field representations that have no
/// single-field borrow available. `build_prune_install`
/// materializes a `Vec<String>` once and lends each entry to the
/// `MessageForMatching` slice via `&projected[i]`.
fn extract_text(item: &ResponseItem) -> String {
    match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .find_map(|c| match c {
                ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                    Some(text.clone())
                }
                ContentItem::InputImage { .. } => None,
            })
            .unwrap_or_default(),
        ResponseItem::Reasoning {
            summary, content, ..
        } => {
            if let Some(items) = content.as_ref()
                && let Some(text) = items
                    .iter()
                    .map(|c| match c {
                        ReasoningItemContent::ReasoningText { text }
                        | ReasoningItemContent::Text { text } => text.clone(),
                    })
                    .next()
            {
                return text;
            }
            summary
                .iter()
                .map(|s| match s {
                    ReasoningItemReasoningSummary::SummaryText { text } => text.clone(),
                })
                .next()
                .unwrap_or_default()
        }
        ResponseItem::FunctionCall {
            name,
            namespace,
            arguments,
            ..
        } => {
            let namespace_line = match namespace.as_deref() {
                Some(ns) => format!("namespace:{ns}\n"),
                None => String::new(),
            };
            format!("tool:{name}\n{namespace_line}input:{arguments}")
        }
        ResponseItem::FunctionCallOutput { call_id, output } => {
            let body = output.body.to_text().unwrap_or_default();
            format!("tool_output:{call_id}\noutput:{body}")
        }
        ResponseItem::CustomToolCall { name, input, .. } => {
            format!("custom_tool:{name}\ninput:{input}")
        }
        ResponseItem::CustomToolCallOutput {
            call_id: _,
            name,
            output,
        } => {
            let body = output.body.to_text().unwrap_or_default();
            let name_str = name.as_deref().unwrap_or("");
            format!("custom_tool_output:{name_str}\noutput:{body}")
        }
        ResponseItem::ToolSearchCall {
            execution,
            arguments,
            ..
        } => {
            let args_str = serde_json::to_string(arguments).unwrap_or_default();
            format!("tool_search:{execution}\narguments:{args_str}")
        }
        ResponseItem::ToolSearchOutput {
            execution,
            status,
            tools,
            ..
        } => {
            let tools_str = serde_json::to_string(tools).unwrap_or_default();
            format!("tool_search_output:{execution}\nstatus:{status}\ntools:{tools_str}")
        }
        ResponseItem::LocalShellCall { action, .. } => {
            let LocalShellAction::Exec(LocalShellExecAction {
                command,
                working_directory,
                ..
            }) = action;
            let cmd = command.join(" ");
            let cwd = working_directory.as_deref().unwrap_or("");
            format!("shell:{cmd}\ncwd:{cwd}")
        }
        ResponseItem::WebSearchCall { action, .. } => match action {
            Some(WebSearchAction::Search { query, queries }) => {
                let q = query.clone().unwrap_or_default();
                let qs = queries
                    .as_deref()
                    .map(|q| q.join("|"))
                    .unwrap_or_default();
                format!("web_search:{q}\nqueries:{qs}")
            }
            Some(WebSearchAction::OpenPage { url }) => {
                let u = url.clone().unwrap_or_default();
                format!("web_open:{u}")
            }
            Some(WebSearchAction::FindInPage { url, pattern }) => {
                let u = url.clone().unwrap_or_default();
                let p = pattern.clone().unwrap_or_default();
                format!("web_find:{u}\npattern:{p}")
            }
            Some(WebSearchAction::Other) => String::new(),
            None => String::new(),
        },
        ResponseItem::ImageGenerationCall {
            revised_prompt,
            result,
            ..
        } => {
            let prompt = revised_prompt.as_deref().unwrap_or("");
            let result_len = result.len();
            format!("image_generation:{prompt}\nresult_len:{result_len}")
        }
        // not model-visible: ghost snapshots are harness-internal
        // commit pointers used for rollback, never shown to the
        // model as conversational content.
        ResponseItem::GhostSnapshot { .. } => String::new(),
        // not model-visible: host-compaction marker carries only
        // an opaque encrypted blob; it does not represent
        // pattern-matchable transcript content.
        ResponseItem::Compaction { .. } => String::new(),
        // unknown variant via #[serde(other)]: nothing to project.
        ResponseItem::Other => String::new(),
    }
}

/// Deterministic id-assignment strategy that survives rollout
/// round-trips.
///
/// [`ResponseItem::Message`] and [`ResponseItem::Reasoning`]
/// carry `#[serde(default, skip_serializing)]` on their `id`
/// field, meaning the raw host id is dropped by the rollout. To
/// keep `anchor_id` references stable across resume, we derive a
/// content-hashed id whenever no persisted id is available. The
/// hash uses role + item-kind + first
/// [`ANCHOR_TEXT_HASH_WINDOW`] characters of extracted text +
/// index so it collides deterministically for identical payloads
/// but is unique for distinct rows within a single history.
pub(crate) fn default_item_id(item: &ResponseItem, index: usize) -> String {
    if let Some(id) = explicit_item_id(item) {
        return id;
    }
    stable_hashed_id(item, index)
}

/// Return a host-provided id for items that carry one and where
/// the value is not empty. Items whose id field is lost over
/// serialization return `None` so [`default_item_id`] falls back
/// to the content-hashed strategy.
fn explicit_item_id(item: &ResponseItem) -> Option<String> {
    match item {
        // Message and Reasoning ids are skipped during rollout
        // serialization; never trust them for stable anchors.
        ResponseItem::Message { .. } | ResponseItem::Reasoning { .. } => None,
        ResponseItem::LocalShellCall {
            id: Some(id),
            call_id,
            ..
        } if !id.is_empty() => Some(id.clone()).or_else(|| call_id.clone()),
        ResponseItem::FunctionCall {
            id: Some(id),
            call_id,
            ..
        } if !id.is_empty() => {
            let _ = call_id;
            Some(id.clone())
        }
        ResponseItem::ToolSearchCall {
            id: Some(id),
            call_id,
            ..
        } if !id.is_empty() => {
            let _ = call_id;
            Some(id.clone())
        }
        ResponseItem::CustomToolCall { id: Some(id), .. } if !id.is_empty() => Some(id.clone()),
        ResponseItem::FunctionCallOutput { call_id, .. } => Some(format!("fco-{call_id}")),
        ResponseItem::CustomToolCallOutput { call_id, .. } => Some(format!("cco-{call_id}")),
        ResponseItem::ToolSearchOutput {
            call_id: Some(call_id),
            ..
        } => Some(format!("tso-{call_id}")),
        _ => None,
    }
}

/// Derive a deterministic hashed anchor id for items whose host
/// id does not survive rollout serialization.
fn stable_hashed_id(item: &ResponseItem, index: usize) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;

    let role = item_role(item);
    let kind = item_kind_tag(item);
    let text = extract_text(item);
    let text_window = match text.char_indices().nth(ANCHOR_TEXT_HASH_WINDOW) {
        Some((byte_idx, _)) => &text[..byte_idx],
        None => text.as_str(),
    };

    let mut hasher = DefaultHasher::new();
    hasher.write(role.as_bytes());
    hasher.write(&[0]);
    hasher.write(kind.as_bytes());
    hasher.write(&[0]);
    hasher.write(text_window.as_bytes());
    hasher.write(&[0]);
    hasher.write(&index.to_le_bytes());
    let digest = hasher.finish();
    format!("{BONSAI_ANCHOR_PREFIX}{digest:016x}")
}

fn item_role(item: &ResponseItem) -> &str {
    match item {
        ResponseItem::Message { role, .. } => role.as_str(),
        ResponseItem::Reasoning { .. } => "reasoning",
        ResponseItem::FunctionCall { .. } | ResponseItem::FunctionCallOutput { .. } => "function",
        ResponseItem::CustomToolCall { .. } | ResponseItem::CustomToolCallOutput { .. } => "custom",
        ResponseItem::ToolSearchCall { .. } | ResponseItem::ToolSearchOutput { .. } => {
            "tool-search"
        }
        ResponseItem::LocalShellCall { .. } => "local-shell",
        ResponseItem::GhostSnapshot { .. } => "ghost-snapshot",
        ResponseItem::WebSearchCall { .. } => "web-search",
        ResponseItem::ImageGenerationCall { .. } => "image-generation",
        ResponseItem::Compaction { .. } => "compaction",
        ResponseItem::Other => "other",
    }
}

fn item_kind_tag(item: &ResponseItem) -> &'static str {
    match item {
        ResponseItem::Message { .. } => "msg",
        ResponseItem::Reasoning { .. } => "reasoning",
        ResponseItem::FunctionCall { .. } => "fn-call",
        ResponseItem::FunctionCallOutput { .. } => "fn-out",
        ResponseItem::CustomToolCall { .. } => "custom-call",
        ResponseItem::CustomToolCallOutput { .. } => "custom-out",
        ResponseItem::ToolSearchCall { .. } => "search-call",
        ResponseItem::ToolSearchOutput { .. } => "search-out",
        ResponseItem::LocalShellCall { .. } => "shell-call",
        ResponseItem::GhostSnapshot { .. } => "ghost",
        ResponseItem::WebSearchCall { .. } => "web",
        ResponseItem::ImageGenerationCall { .. } => "image",
        ResponseItem::Compaction { .. } => "compact",
        ResponseItem::Other => "other",
    }
}

/// Shallow tool-call pairing flags: any `FunctionCall`,
/// `CustomToolCall`, or `LocalShellCall` whose matching
/// `*Output` row lives outside the candidate range is flagged
/// `malformed`, as is any orphan output whose originating call
/// does not appear in the history at all. [`validate_range`]
/// rejects ranges containing malformed rows with
/// [`GuardError::MalformedRange`], so the side-crate MUSTs in
/// spec §2 stay enforced when a prune range cuts through an
/// incomplete tool-call pair.
///
/// `archived_flags` describes which history rows are already
/// inside an existing archive. Rows inside an existing archive
/// are treated as present (their absence from the candidate range
/// cannot make their counterpart malformed) so that nested
/// archives remain consistent with the `in_archive` guard.
fn compute_malformed_flags(
    history: &[ResponseItem],
    archived_flags: &[bool],
) -> Result<Vec<bool>, GuardError> {
    if history.len() != archived_flags.len() {
        return Err(GuardError::Internal {
            context: "history/archived_flags length mismatch",
        });
    }

    // Collect the `call_id`s of every call + output row in the
    // entire history so orphans (no pair anywhere) can be flagged
    // without depending on range boundaries.
    let mut call_ids_with_call: HashSet<&str> = HashSet::new();
    let mut call_ids_with_output: HashSet<&str> = HashSet::new();

    for item in history {
        match item {
            ResponseItem::FunctionCall { call_id, .. } => {
                call_ids_with_call.insert(call_id.as_str());
            }
            ResponseItem::CustomToolCall { call_id, .. } => {
                call_ids_with_call.insert(call_id.as_str());
            }
            ResponseItem::LocalShellCall {
                call_id: Some(call_id),
                ..
            } => {
                call_ids_with_call.insert(call_id.as_str());
            }
            ResponseItem::ToolSearchCall {
                call_id: Some(call_id),
                ..
            } => {
                call_ids_with_call.insert(call_id.as_str());
            }
            ResponseItem::FunctionCallOutput { call_id, .. } => {
                call_ids_with_output.insert(call_id.as_str());
            }
            ResponseItem::CustomToolCallOutput { call_id, .. } => {
                call_ids_with_output.insert(call_id.as_str());
            }
            ResponseItem::ToolSearchOutput {
                call_id: Some(call_id),
                ..
            } => {
                call_ids_with_output.insert(call_id.as_str());
            }
            _ => {}
        }
    }

    // Compute orphan flags and mask archived rows in a single
    // pass. Rows inside an existing archive cannot be malformed for
    // the purposes of pruning: the guard layer already refuses to
    // treat them as boundaries.
    let flags = history
        .iter()
        .zip(archived_flags.iter())
        .map(|(item, archived)| {
            let orphan = match item {
                ResponseItem::FunctionCall { call_id, .. }
                | ResponseItem::CustomToolCall { call_id, .. } => {
                    !call_ids_with_output.contains(call_id.as_str())
                }
                ResponseItem::LocalShellCall {
                    call_id: Some(call_id),
                    ..
                }
                | ResponseItem::ToolSearchCall {
                    call_id: Some(call_id),
                    ..
                } => !call_ids_with_output.contains(call_id.as_str()),
                ResponseItem::FunctionCallOutput { call_id, .. }
                | ResponseItem::CustomToolCallOutput { call_id, .. } => {
                    !call_ids_with_call.contains(call_id.as_str())
                }
                ResponseItem::ToolSearchOutput {
                    call_id: Some(call_id),
                    ..
                } => !call_ids_with_call.contains(call_id.as_str()),
                _ => false,
            };
            orphan && !archived
        })
        .collect();

    Ok(flags)
}

/// Second-pass malformed check that reflects boundary-relative
/// pairing: rows whose call-id pair falls OUTSIDE the candidate
/// `[start_index, end_index]` inclusive range are flagged
/// malformed. Used to set `MessageForMatching::malformed` for the
/// rows the guard will inspect.
fn malformed_flags_for_range(
    history: &[ResponseItem],
    archived_flags: &[bool],
    start: usize,
    end: usize,
) -> Result<Vec<bool>, GuardError> {
    if history.len() != archived_flags.len() {
        return Err(GuardError::Internal {
            context: "history/archived_flags length mismatch",
        });
    }
    if history.is_empty() {
        return Ok(Vec::new());
    }

    // Begin with the global orphan-pairing flags so rows that
    // have no pair anywhere stay marked regardless of the range.
    let mut flags = compute_malformed_flags(history, archived_flags)?;

    // Any call or output row whose pair lives outside the
    // candidate range counts as malformed for this prune. We only
    // mark rows actually inside the range; rows outside the range
    // are irrelevant to `validate_range`'s inclusive walk.
    if start > end || end >= history.len() {
        return Ok(flags);
    }

    let in_range_ids: HashSet<&str> = history[start..=end]
        .iter()
        .filter_map(|item| match item {
            ResponseItem::FunctionCall { call_id, .. }
            | ResponseItem::CustomToolCall { call_id, .. }
            | ResponseItem::FunctionCallOutput { call_id, .. }
            | ResponseItem::CustomToolCallOutput { call_id, .. } => Some(call_id.as_str()),
            ResponseItem::LocalShellCall {
                call_id: Some(call_id),
                ..
            }
            | ResponseItem::ToolSearchCall {
                call_id: Some(call_id),
                ..
            }
            | ResponseItem::ToolSearchOutput {
                call_id: Some(call_id),
                ..
            } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();

    for (idx, item) in history.iter().enumerate().take(end + 1).skip(start) {
        let call_id = match item {
            ResponseItem::FunctionCall { call_id, .. }
            | ResponseItem::CustomToolCall { call_id, .. }
            | ResponseItem::FunctionCallOutput { call_id, .. }
            | ResponseItem::CustomToolCallOutput { call_id, .. } => Some(call_id.as_str()),
            ResponseItem::LocalShellCall {
                call_id: Some(call_id),
                ..
            }
            | ResponseItem::ToolSearchCall {
                call_id: Some(call_id),
                ..
            }
            | ResponseItem::ToolSearchOutput {
                call_id: Some(call_id),
                ..
            } => Some(call_id.as_str()),
            _ => None,
        };
        if let Some(call_id) = call_id {
            // If this row is inside the range but its pair is
            // not, the prune would sever the pair. Only flag when
            // a matching pair exists somewhere outside the range
            // — truly orphaned pairs stay flagged by the global
            // pass regardless of range.
            let has_outside_pair = history.iter().enumerate().any(|(other_idx, other)| {
                if other_idx >= start && other_idx <= end {
                    return false;
                }
                other_call_id(other) == Some(call_id)
            });
            if has_outside_pair && !in_range_ids.contains(call_id) {
                // unreachable in practice because the row itself
                // is inside the range, but guard explicitly for
                // clarity.
                flags[idx] = true;
            }
            if has_outside_pair {
                // The companion row is outside this range — the
                // prune would leave a dangling call or output.
                flags[idx] = true;
            }
        }
    }

    Ok(flags)
}

fn other_call_id(item: &ResponseItem) -> Option<&str> {
    match item {
        ResponseItem::FunctionCall { call_id, .. }
        | ResponseItem::CustomToolCall { call_id, .. }
        | ResponseItem::FunctionCallOutput { call_id, .. }
        | ResponseItem::CustomToolCallOutput { call_id, .. } => Some(call_id.as_str()),
        ResponseItem::LocalShellCall {
            call_id: Some(call_id),
            ..
        }
        | ResponseItem::ToolSearchCall {
            call_id: Some(call_id),
            ..
        }
        | ResponseItem::ToolSearchOutput {
            call_id: Some(call_id),
            ..
        } => Some(call_id.as_str()),
        _ => None,
    }
}

/// Given a live history and validated prune arguments, produce
/// the replacement history, the durable archive payload and the
/// compacted rollout item. Returns a [`GuardError`] if the
/// arguments fail validation.
///
/// Mismatched parallel slices return
/// [`GuardError::Internal`] rather than panicking in release.
pub(crate) fn build_prune_install(
    history: &[ResponseItem],
    archived_flags: &[bool],
    args: PruneArgs,
) -> Result<PruneInstall, GuardError> {
    if history.len() != archived_flags.len() {
        // Previously this was `assert_eq!`, which crashed a
        // tool handler on mismatched inputs. The typed error
        // keeps release builds alive; callers surface it to the
        // model. We also trace-log the breach so debug builds
        // can still notice the caller invariant violation
        // without aborting.
        tracing::error!(
            target: "context_bonsai",
            history_len = history.len(),
            flags_len = archived_flags.len(),
            "context_bonsai: archived_flags length did not match history length"
        );
        return Err(GuardError::Internal {
            context: "history/archived_flags length mismatch",
        });
    }

    let summary = validate_summary(&args.summary)?;
    let index_terms = validate_index_terms(&args.index_terms)?;

    let ids: Vec<String> = history
        .iter()
        .enumerate()
        .map(|(idx, item)| default_item_id(item, idx))
        .collect();

    // Materialize the projected text for every item once so the
    // owned `String`s outlive both `compute_malformed_flags` and
    // the `resolve_pattern` / `validate_range` chain. The
    // `MessageForMatching` slice borrows from this `Vec` via
    // `&projected_text[i]`.
    let projected_text: Vec<String> = history.iter().map(extract_text).collect();

    // First pass: compute global orphan-pairing flags so
    // `resolve_pattern` never returns a malformed candidate.
    let global_malformed = compute_malformed_flags(history, archived_flags)?;
    let projections: Vec<MessageForMatching<'_>> = history
        .iter()
        .zip(ids.iter())
        .zip(projected_text.iter())
        .zip(archived_flags.iter())
        .zip(global_malformed.iter())
        .map(|((((item, id), text), archived), malformed)| {
            project_message_for_matching(item, id.as_str(), text.as_str(), *archived, *malformed)
        })
        .collect();

    let start = resolve_pattern(&projections, &args.from_pattern, "from")?;
    let end = resolve_pattern(&projections, &args.to_pattern, "to")?;

    // Second pass: compute range-aware malformed flags so
    // `validate_range` rejects ranges that sever a tool-call pair
    // at their boundary.
    let range_malformed =
        malformed_flags_for_range(history, archived_flags, start.index, end.index)?;
    let range_projections: Vec<MessageForMatching<'_>> = history
        .iter()
        .zip(ids.iter())
        .zip(projected_text.iter())
        .zip(archived_flags.iter())
        .zip(range_malformed.iter())
        .map(|((((item, id), text), archived), malformed)| {
            project_message_for_matching(item, id.as_str(), text.as_str(), *archived, *malformed)
        })
        .collect();
    validate_range(&range_projections, &start, &end)?;

    let meta = BonsaiArchiveMeta {
        anchor_id: start.id.clone(),
        range_end_id: end.id.clone(),
        summary,
        index_terms,
        reason: args.reason.and_then(|r| {
            let trimmed = r.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        }),
    };

    let placeholder_text = render_placeholder(PlaceholderFields::from(&meta));
    let placeholder_item = ResponseItem::Message {
        id: None,
        role: "assistant".to_string(),
        content: vec![ContentItem::OutputText {
            text: placeholder_text.clone(),
        }],
        end_turn: None,
        phase: None,
    };

    // Slice the archived range out of the live history and
    // replace it with the placeholder. Anything before and
    // after the range is preserved verbatim.
    let mut replacement_history: Vec<ResponseItem> = Vec::with_capacity(history.len());
    replacement_history.extend(history[..start.index].iter().cloned());
    replacement_history.push(placeholder_item);
    replacement_history.extend(history[end.index + 1..].iter().cloned());

    let archived_history: Vec<ResponseItem> = history[start.index..=end.index].to_vec();
    let payload = BonsaiArchivePayload::new(meta.clone(), archived_history);

    let compacted_item = CompactedItem {
        message: placeholder_text,
        replacement_history: Some(replacement_history.clone()),
        bonsai_archive: Some(payload),
    };

    Ok(PruneInstall {
        replacement_history,
        compacted_item,
        anchor_id: meta.anchor_id,
        range_end_id: meta.range_end_id,
    })
}

/// Errors that can surface from the retrieve path.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub(crate) enum RetrieveError {
    #[error("no archive found for anchor_id {anchor_id}")]
    Missing { anchor_id: String },
    #[error("archive payload missing archived_history; persisted shape predates bonsai")]
    LegacyPayload,
    #[error(transparent)]
    Guard(#[from] GuardError),
}

/// Given the current live history (which must contain the
/// placeholder), the matching persisted archive and the guard
/// flag disallowing same-step retrieval, restore the archived
/// range verbatim.
pub(crate) fn build_retrieve_install(
    live_history: &[ResponseItem],
    archive: &BonsaiArchivePayload,
    same_step_guard: bool,
) -> Result<Vec<ResponseItem>, RetrieveError> {
    if same_step_guard {
        return Err(RetrieveError::Guard(GuardError::SameStepRetrieve));
    }
    if archive.archived_history.is_empty() {
        return Err(RetrieveError::LegacyPayload);
    }

    // Find the placeholder by scanning for a Message whose first
    // content item begins with the canonical placeholder prefix
    // for this anchor.
    let placeholder_marker = format!(
        "[PRUNED: {} to {}]",
        archive.meta.anchor_id, archive.meta.range_end_id
    );
    let placeholder_index = live_history.iter().position(|item| {
        matches!(
            item,
            ResponseItem::Message { content, .. }
                if content.iter().any(|c| matches!(
                    c,
                    ContentItem::OutputText { text } if text.starts_with(&placeholder_marker)
                ))
        )
    });

    let Some(idx) = placeholder_index else {
        return Err(RetrieveError::Missing {
            anchor_id: archive.meta.anchor_id.clone(),
        });
    };

    let mut restored: Vec<ResponseItem> =
        Vec::with_capacity(live_history.len() - 1 + archive.archived_history.len());
    restored.extend(live_history[..idx].iter().cloned());
    restored.extend(archive.archived_history.iter().cloned());
    restored.extend(live_history[idx + 1..].iter().cloned());
    Ok(restored)
}

/// Find the persisted bonsai archive payload that matches a
/// given anchor id. Returns `None` if no matching archive is in
/// the provided compaction entries.
///
/// The live retrieve path uses the in-memory
/// [`SessionState::bonsai_archive`](crate::state::session::SessionState::bonsai_archive)
/// cache; this helper is retained for reconstruction-style tests
/// and future batch-scan workflows that re-derive archives
/// straight from persisted rollout items.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn find_archive_by_anchor<'a>(
    compactions: impl IntoIterator<Item = &'a CompactedItem>,
    anchor_id: &str,
) -> Option<&'a BonsaiArchivePayload> {
    compactions
        .into_iter()
        .filter_map(|c| c.bonsai_archive.as_ref())
        .find(|payload| payload.meta.anchor_id == anchor_id)
}

#[cfg(test)]
#[path = "context_bonsai_tests.rs"]
mod tests;
