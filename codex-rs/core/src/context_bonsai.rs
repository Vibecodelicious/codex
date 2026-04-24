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
//!
//! Several items are marked `allow(dead_code)` because the tool
//! handler and session wiring that will call them land in
//! follow-up iterations of this story. The colocated tests
//! exercise every such item, so removing the allow later is a
//! mechanical change.

#![allow(dead_code)]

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
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::BonsaiArchivePayload;
use codex_protocol::protocol::CompactedItem;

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
/// available, and falling back to the item's zero-based index.
pub(crate) fn project_message_for_matching<'a>(
    item: &'a ResponseItem,
    id: &'a str,
    in_archive: bool,
) -> MessageForMatching<'a> {
    MessageForMatching {
        id,
        text: extract_text(item),
        in_archive,
        // The wrapper does not currently mark items malformed;
        // Codex tool-call/function-call sequences are sanitized
        // by the context manager before entering history. Future
        // iterations may set this flag for tool-call rows whose
        // matching `FunctionCallOutput` is missing.
        malformed: false,
    }
}

/// Extract a human-visible text projection for pattern matching.
/// Returns a reference to a field of the enum variant where
/// possible; otherwise returns an empty slice so the row simply
/// does not match any pattern.
fn extract_text(item: &ResponseItem) -> &str {
    match item {
        ResponseItem::Message { content, .. } => content
            .iter()
            .find_map(|c| match c {
                ContentItem::InputText { text } | ContentItem::OutputText { text } => Some(text.as_str()),
                ContentItem::InputImage { .. } => None,
            })
            .unwrap_or(""),
        ResponseItem::FunctionCall { arguments, .. } => arguments.as_str(),
        ResponseItem::CustomToolCall { input, .. } => input.as_str(),
        ResponseItem::CustomToolCallOutput { .. }
        | ResponseItem::FunctionCallOutput { .. }
        | ResponseItem::ToolSearchCall { .. }
        | ResponseItem::ToolSearchOutput { .. }
        | ResponseItem::LocalShellCall { .. }
        | ResponseItem::Reasoning { .. }
        | ResponseItem::GhostSnapshot { .. }
        | ResponseItem::WebSearchCall { .. }
        | ResponseItem::ImageGenerationCall { .. }
        | ResponseItem::Compaction { .. }
        | ResponseItem::Other => "",
    }
}

/// Default id-assignment strategy: use the item's own id field
/// if present, otherwise synthesize a stable id from the item's
/// position. The id is the rollout anchor the side crate stores
/// in the archive payload.
pub(crate) fn default_item_id(item: &ResponseItem, index: usize) -> String {
    match item {
        ResponseItem::Message { id: Some(id), .. } => id.clone(),
        ResponseItem::Reasoning { id, .. } if !id.is_empty() => id.clone(),
        ResponseItem::LocalShellCall { id: Some(id), .. }
        | ResponseItem::FunctionCall { id: Some(id), .. }
        | ResponseItem::ToolSearchCall { id: Some(id), .. }
        | ResponseItem::CustomToolCall { id: Some(id), .. } => id.clone(),
        ResponseItem::FunctionCallOutput { call_id, .. } => format!("fco-{call_id}"),
        _ => format!("idx-{index}"),
    }
}

/// Given a live history and validated prune arguments, produce
/// the replacement history, the durable archive payload and the
/// compacted rollout item. Returns a [`GuardError`] if the
/// arguments fail validation.
pub(crate) fn build_prune_install(
    history: &[ResponseItem],
    archived_flags: &[bool],
    args: PruneArgs,
) -> Result<PruneInstall, GuardError> {
    assert_eq!(
        history.len(),
        archived_flags.len(),
        "archived_flags must align with history slice"
    );

    let summary = validate_summary(&args.summary)?;
    let index_terms = validate_index_terms(&args.index_terms)?;

    let ids: Vec<String> = history
        .iter()
        .enumerate()
        .map(|(idx, item)| default_item_id(item, idx))
        .collect();
    let projections: Vec<MessageForMatching<'_>> = history
        .iter()
        .zip(ids.iter())
        .zip(archived_flags.iter())
        .map(|((item, id), archived)| project_message_for_matching(item, id.as_str(), *archived))
        .collect();

    let start = resolve_pattern(&projections, &args.from_pattern, "from")?;
    let end = resolve_pattern(&projections, &args.to_pattern, "to")?;
    validate_range(&projections, &start, &end)?;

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
    let placeholder_marker = format!("[PRUNED: {} to {}]", archive.meta.anchor_id, archive.meta.range_end_id);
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

    let mut restored: Vec<ResponseItem> = Vec::with_capacity(
        live_history.len() - 1 + archive.archived_history.len(),
    );
    restored.extend(live_history[..idx].iter().cloned());
    restored.extend(archive.archived_history.iter().cloned());
    restored.extend(live_history[idx + 1..].iter().cloned());
    Ok(restored)
}

/// Find the persisted bonsai archive payload that matches a
/// given anchor id. Returns `None` if no matching
/// archive is in the provided compaction entries.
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
