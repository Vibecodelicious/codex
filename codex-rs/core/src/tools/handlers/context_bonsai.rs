//! Tool handlers for `context-bonsai-prune` and
//! `context-bonsai-retrieve`.
//!
//! These are thin glue layers: they parse arguments, call into the
//! side-crate-backed wrapper in [`crate::context_bonsai`], and
//! hand the resulting install off to the session through
//! [`Session::apply_bonsai_prune`] / [`Session::apply_bonsai_retrieve`].

use serde::Deserialize;

use crate::context_bonsai::PruneArgs;
use crate::context_bonsai::RetrieveError;
use crate::context_bonsai::build_prune_install;
use crate::function_tool::FunctionCallError;
use crate::tools::context::FunctionToolOutput;
use crate::tools::context::ToolInvocation;
use crate::tools::context::ToolPayload;
use crate::tools::handlers::parse_arguments;
use crate::tools::registry::ToolHandler;
use crate::tools::registry::ToolKind;

#[derive(Debug, Deserialize)]
struct PruneArgsWire {
    from_pattern: String,
    to_pattern: String,
    summary: String,
    #[serde(default)]
    index_terms: Vec<String>,
    #[serde(default)]
    reason: Option<String>,
}

impl From<PruneArgsWire> for PruneArgs {
    fn from(wire: PruneArgsWire) -> Self {
        Self {
            from_pattern: wire.from_pattern,
            to_pattern: wire.to_pattern,
            summary: wire.summary,
            index_terms: wire.index_terms,
            reason: wire.reason,
        }
    }
}

pub struct ContextBonsaiPruneHandler;

impl ToolHandler for ContextBonsaiPruneHandler {
    type Output = FunctionToolOutput;

    fn kind(&self) -> ToolKind {
        ToolKind::Function
    }

    async fn handle(
        &self,
        invocation: ToolInvocation,
    ) -> Result<Self::Output, FunctionCallError> {
        let ToolInvocation {
            session, payload, ..
        } = invocation;

        let arguments = match payload {
            ToolPayload::Function { arguments } => arguments,
            _ => {
                return Err(FunctionCallError::RespondToModel(
                    "context-bonsai-prune handler received unsupported payload".to_string(),
                ));
            }
        };

        let wire: PruneArgsWire = parse_arguments(&arguments)?;
        let args: PruneArgs = wire.into();

        // The current live history feeds pattern resolution.
        // `archived_flags` is all-false today because Codex does
        // not embed bonsai placeholders back into the live
        // history as an "archived" state — retrieve removes the
        // placeholder entirely. Future iterations that preserve
        // placeholder rows will flip the flag for those rows.
        let history = session.clone_history().await.raw_items().to_vec();
        let archived_flags = vec![false; history.len()];

        let install = match build_prune_install(&history, &archived_flags, args) {
            Ok(install) => install,
            Err(err) => {
                return Err(FunctionCallError::RespondToModel(format!(
                    "context-bonsai-prune rejected: {err}"
                )));
            }
        };

        let anchor_id = install.anchor_id.clone();
        let range_end_id = install.range_end_id.clone();
        let _turn_seq = session.apply_bonsai_prune(install).await;

        Ok(FunctionToolOutput::from_text(
            format!(
                "Archived range {anchor_id} to {range_end_id}. The live transcript now shows a placeholder; use context-bonsai-retrieve with anchor_id {anchor_id} to restore it."
            ),
            Some(true),
        ))
    }
}

#[derive(Debug, Deserialize)]
struct RetrieveArgsWire {
    anchor_id: String,
}

pub struct ContextBonsaiRetrieveHandler;

impl ToolHandler for ContextBonsaiRetrieveHandler {
    type Output = FunctionToolOutput;

    fn kind(&self) -> ToolKind {
        ToolKind::Function
    }

    async fn handle(
        &self,
        invocation: ToolInvocation,
    ) -> Result<Self::Output, FunctionCallError> {
        let ToolInvocation {
            session, payload, ..
        } = invocation;

        let arguments = match payload {
            ToolPayload::Function { arguments } => arguments,
            _ => {
                return Err(FunctionCallError::RespondToModel(
                    "context-bonsai-retrieve handler received unsupported payload".to_string(),
                ));
            }
        };

        let wire: RetrieveArgsWire = parse_arguments(&arguments)?;
        let anchor_id = wire.anchor_id.trim().to_string();
        if anchor_id.is_empty() {
            return Err(FunctionCallError::RespondToModel(
                "anchor_id must be a non-empty string".to_string(),
            ));
        }

        match session.apply_bonsai_retrieve(&anchor_id).await {
            Ok(()) => Ok(FunctionToolOutput::from_text(
                format!("Restored bonsai archive {anchor_id} into the live transcript."),
                Some(true),
            )),
            Err(RetrieveError::Missing { anchor_id }) => {
                Err(FunctionCallError::RespondToModel(format!(
                    "no bonsai archive found for anchor_id {anchor_id}"
                )))
            }
            Err(err) => Err(FunctionCallError::RespondToModel(format!(
                "context-bonsai-retrieve rejected: {err}"
            ))),
        }
    }
}
