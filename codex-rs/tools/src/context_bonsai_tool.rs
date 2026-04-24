//! Tool specs for the Context Bonsai prune/retrieve operations.
//!
//! These specs are registered by
//! [`crate::tool_registry_plan::build_tool_registry_plan`] so the
//! Codex host can expose `context-bonsai-prune` and
//! `context-bonsai-retrieve` to the model through the same
//! registry used by every other function-call tool.
//!
//! The name constants MUST mirror the canonical names exported by
//! the `codex-context-bonsai` side crate so the contract stays
//! single-sourced across ports.

use crate::JsonSchema;
use crate::ResponsesApiTool;
use crate::ToolSpec;
use std::collections::BTreeMap;

/// Canonical model-facing tool name for the prune operation.
pub const CONTEXT_BONSAI_PRUNE_TOOL_NAME: &str = "context-bonsai-prune";

/// Canonical model-facing tool name for the retrieve operation.
pub const CONTEXT_BONSAI_RETRIEVE_TOOL_NAME: &str = "context-bonsai-retrieve";

/// Build the `context-bonsai-prune` tool spec.
pub fn create_context_bonsai_prune_tool() -> ToolSpec {
    let properties = BTreeMap::from([
        (
            "from_pattern".to_string(),
            JsonSchema::string(Some(
                "Substring that uniquely identifies the first message of the range to archive."
                    .to_string(),
            )),
        ),
        (
            "to_pattern".to_string(),
            JsonSchema::string(Some(
                "Substring that uniquely identifies the last message of the range to archive."
                    .to_string(),
            )),
        ),
        (
            "summary".to_string(),
            JsonSchema::string(Some(
                "Plain-text summary of the archived range. Surfaced inside the placeholder."
                    .to_string(),
            )),
        ),
        (
            "index_terms".to_string(),
            JsonSchema::array(
                JsonSchema::string(None),
                Some(
                    "Non-empty list of index terms the model can use to rediscover the archive later."
                        .to_string(),
                ),
            ),
        ),
        (
            "reason".to_string(),
            JsonSchema::string(Some(
                "Optional rationale for archiving this range.".to_string(),
            )),
        ),
    ]);

    ToolSpec::Function(ResponsesApiTool {
        name: CONTEXT_BONSAI_PRUNE_TOOL_NAME.to_string(),
        description: "Archive a contiguous range of the current transcript behind a placeholder, moving its content into durable bonsai storage so the live context stays focused.".to_string(),
        strict: false,
        defer_loading: None,
        parameters: JsonSchema::object(
            properties,
            Some(vec![
                "from_pattern".to_string(),
                "to_pattern".to_string(),
                "summary".to_string(),
                "index_terms".to_string(),
            ]),
            Some(false.into()),
        ),
        output_schema: None,
    })
}

/// Build the `context-bonsai-retrieve` tool spec.
pub fn create_context_bonsai_retrieve_tool() -> ToolSpec {
    let properties = BTreeMap::from([(
        "anchor_id".to_string(),
        JsonSchema::string(Some(
            "Anchor id returned by a prior prune operation; identifies which archive to restore."
                .to_string(),
        )),
    )]);

    ToolSpec::Function(ResponsesApiTool {
        name: CONTEXT_BONSAI_RETRIEVE_TOOL_NAME.to_string(),
        description: "Restore a previously archived bonsai range into the live transcript, identified by its anchor id.".to_string(),
        strict: false,
        defer_loading: None,
        parameters: JsonSchema::object(
            properties,
            Some(vec!["anchor_id".to_string()]),
            Some(false.into()),
        ),
        output_schema: None,
    })
}
