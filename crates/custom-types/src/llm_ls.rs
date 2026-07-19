use std::{fmt::Display, path::PathBuf};

use lsp_types::TextDocumentPositionParams;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

const HF_INFERENCE_API_HOSTNAME: &str = "api-inference.huggingface.co";

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AcceptCompletionParams {
    pub request_id: Uuid,
    pub accepted_completion: u32,
    pub shown_completions: Vec<u32>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RejectCompletionParams {
    pub request_id: Uuid,
    pub shown_completions: Vec<u32>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Ide {
    Neovim,
    VSCode,
    JetBrains,
    Emacs,
    Jupyter,
    Sublime,
    VisualStudio,
    #[default]
    Unknown,
}

impl Display for Ide {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.serialize(f)
    }
}

fn parse_ide<'de, D>(d: D) -> std::result::Result<Ide, D::Error>
where
    D: Deserializer<'de>,
{
    Option::deserialize(d).map(|b| b.unwrap_or_default())
}

fn parse_url<'de, D>(d: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Option::deserialize(d).map(|b| b.unwrap_or_else(hf_default_url))
}

fn hf_default_url() -> String {
    format!("https://{HF_INFERENCE_API_HOSTNAME}")
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "lowercase", tag = "backend")]
pub enum Backend {
    HuggingFace {
        #[serde(default = "hf_default_url", deserialize_with = "parse_url")]
        url: String,
    },
    LlamaCpp {
        url: String,
    },
    Ollama {
        url: String,
    },
    OpenAi {
        url: String,
    },
    #[serde(rename = "llm-crate")]
    LlmCrate {
        provider: String,
        url: Option<String>,
    },
    Tgi {
        url: String,
    },
}

impl Default for Backend {
    fn default() -> Self {
        Self::HuggingFace {
            url: hf_default_url(),
        }
    }
}

impl Backend {
    pub fn is_using_inference_api(&self) -> bool {
        match self {
            Self::HuggingFace { url } => url.contains(HF_INFERENCE_API_HOSTNAME),
            _ => false,
        }
    }

    pub fn url(self) -> String {
        match self {
            Self::HuggingFace { url } => url,
            Self::LlamaCpp { url } => url,
            Self::Ollama { url } => url,
            Self::OpenAi { url } => url,
            Self::LlmCrate { url, .. } => url.unwrap_or_default(),
            Self::Tgi { url } => url,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llm_crate_backend_accepts_an_optional_url() {
        let backend: Backend = serde_json::from_value(serde_json::json!({
            "backend": "llm-crate",
            "provider": "openai",
            "url": "https://example.com/v1"
        }))
        .unwrap();

        assert!(matches!(
            backend,
            Backend::LlmCrate {
                provider,
                url: Some(url)
            } if provider == "openai" && url == "https://example.com/v1"
        ));
    }

    #[test]
    fn llm_crate_backend_does_not_require_a_url() {
        let backend: Backend = serde_json::from_value(serde_json::json!({
            "backend": "llm-crate",
            "provider": "google"
        }))
        .unwrap();

        assert!(matches!(backend, Backend::LlmCrate { url: None, .. }));
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct FimParams {
    pub enabled: bool,
    pub prefix: String,
    pub middle: String,
    pub suffix: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum TokenizerConfig {
    Local {
        path: PathBuf,
    },
    HuggingFace {
        repository: String,
        api_token: Option<String>,
    },
    Download {
        url: String,
        to: PathBuf,
    },
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GetCompletionsParams {
    #[serde(flatten)]
    pub text_document_position: TextDocumentPositionParams,
    #[serde(default)]
    #[serde(deserialize_with = "parse_ide")]
    pub ide: Ide,
    pub fim: FimParams,
    pub api_token: Option<String>,
    pub model: String,
    #[serde(flatten)]
    pub backend: Backend,
    pub tokens_to_clear: Vec<String>,
    pub tokenizer_config: Option<TokenizerConfig>,
    pub context_window: usize,
    pub tls_skip_verify_insecure: bool,
    #[serde(default)]
    pub request_body: Map<String, Value>,
    #[serde(default)]
    pub disable_url_path_completion: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Completion {
    pub generated_text: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct GetCompletionsResult {
    pub request_id: Uuid,
    pub completions: Vec<Completion>,
}
