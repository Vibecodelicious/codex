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
use codex_context_bonsai::PlaceholderFields;
use codex_context_bonsai::render_placeholder;
use codex_context_bonsai::resolve_pattern;
use codex_context_bonsai::validate_index_terms;
use codex_context_bonsai::validate_range;
use codex_context_bonsai::validate_summary;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ReasoningItemContent;
use codex_protocol::models::ReasoningItemReasoningSummary;
use codex_protocol::models::ResponseItem;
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

/// Compute a `MessageForMatching` projection for a single
/// [`ResponseItem`] and assign it a stable id. The caller should
/// map over the raw history slice and produce a stable id per
/// item — typically using the item's own id fields where
/// available, and falling back to a content-hashed stable id.
///
/// `malformed` is pre-computed by [`compute_malformed_flags`] so
/// this helper stays synchronous and cheap.
pub(crate) fn project_message_for_matching<'a>(
    item: &'a ResponseItem,
    id: &'a str,
    in_archive: bool,
    malformed: bool,
) -> MessageForMatching<'a> {
    MessageForMatching {
        id,
        text: extract_text(item),
        in_archive,
        malformed,
    }
}

/// Extract a human-visible text projection for pattern matching.
/// Returns a reference to a field of the enum variant where
/// possible; otherwise returns an empty slice so the row simply
/// does not match any pattern.
///
/// Reasoning items surface their first available reasoning-text
/// chunk (or summary as fallback) so that prune patterns can
/// target reasoning content per the shared spec.
fn extract_text(item: &ResponseItem) -> &str {
    match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .find_map(|c| match c {
                ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                    Some(text.as_str())
                }
                ContentItem::InputImage { .. } => None,
            })
            .unwrap_or(""),
        ResponseItem::FunctionCall { arguments, .. } => arguments.as_str(),
        ResponseItem::CustomToolCall { input, .. } => input.as_str(),
        ResponseItem::Reasoning {
            summary, content, ..
        } => {
            if let Some(items) = content.as_ref()
                && let Some(text) = items.iter().map(|c| match c {
                    ReasoningItemContent::ReasoningText { text }
                    | ReasoningItemContent::Text { text } => text.as_str(),
                }).next()
            {
                return text;
            }
            summary
                .iter()
                .map(|s| match s {
                    ReasoningItemReasoningSummary::SummaryText { text } => text.as_str(),
                })
                .next()
                .unwrap_or("")
        }
        ResponseItem::CustomToolCallOutput { .. }
        | ResponseItem::FunctionCallOutput { .. }
        | ResponseItem::ToolSearchCall { .. }
        | ResponseItem::ToolSearchOutput { .. }
        | ResponseItem::LocalShellCall { .. }
        | ResponseItem::GhostSnapshot { .. }
        | ResponseItem::WebSearchCall { .. }
        | ResponseItem::ImageGenerationCall { .. }
        | ResponseItem::Compaction { .. }
        | ResponseItem::Other => "",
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
    let text_window = text
        .char_indices()
        .nth(ANCHOR_TEXT_HASH_WINDOW)
        .map(|(byte_idx, _)| &text[..byte_idx])
        .unwrap_or(text);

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

    // First pass: compute global orphan-pairing flags so
    // `resolve_pattern` never returns a malformed candidate.
    let global_malformed = compute_malformed_flags(history, archived_flags)?;
    let projections: Vec<MessageForMatching<'_>> = history
        .iter()
        .zip(ids.iter())
        .zip(archived_flags.iter())
        .zip(global_malformed.iter())
        .map(|(((item, id), archived), malformed)| {
            project_message_for_matching(item, id.as_str(), *archived, *malformed)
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
        .zip(archived_flags.iter())
        .zip(range_malformed.iter())
        .map(|(((item, id), archived), malformed)| {
            project_message_for_matching(item, id.as_str(), *archived, *malformed)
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
