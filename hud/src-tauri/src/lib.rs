use serde::Serialize;
use std::env;
use std::fs;
use std::path::PathBuf;
use tauri::Window;

#[derive(Serialize)]
struct DaemonConfigPayload {
    host: String,
    port: u16,
    token: String,
    token_path: String,
}

fn default_token_path() -> PathBuf {
    if let Some(home) = dirs::home_dir() {
        return home.join(".local").join("share").join("jarvis").join("daemon.token");
    }
    PathBuf::from(".local/share/jarvis/daemon.token")
}

/// Reads the loopback jarvisd WebSocket port and 0600-protected auth token on the native side
/// so the WebView never needs manual token entry.
#[tauri::command]
fn get_daemon_config() -> DaemonConfigPayload {
    let host = env::var("JARVIS_DAEMON_HOST")
        .ok()
        .filter(|h| matches!(h.as_str(), "127.0.0.1" | "localhost" | "::1"))
        .unwrap_or_else(|| "127.0.0.1".to_string());

    let port = env::var("JARVIS_DAEMON_PORT")
        .ok()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(8765);

    let token_path = env::var("JARVIS_DAEMON_TOKEN_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|_| default_token_path());

    let token = env::var("JARVIS_DAEMON_TOKEN")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            fs::read_to_string(&token_path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default();

    DaemonConfigPayload {
        host,
        port,
        token,
        token_path: token_path.display().to_string(),
    }
}

/// Hides the overlay cleanly without shutting down the background jarvisd daemon.
#[tauri::command]
fn hide_window(window: Window) -> Result<(), String> {
    window.hide().map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![get_daemon_config, hide_window])
        .run(tauri::generate_context!())
        .expect("error while running JARVIS HUD");
}
