#![cfg(unix)]
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct Fixture {
    path: PathBuf,
    child: Child,
    host: String,
    token: String,
}
impl Fixture {
    fn setup() -> Self {
        let name = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("wolf-http-{name}-{}", std::process::id()));
        fs::create_dir_all(path.join("backend")).unwrap();
        let game = path.join("game data ' with spaces");
        fs::create_dir(&game).unwrap();
        for f in [
            "AUDIOHED", "AUDIOT", "GAMEMAPS", "MAPHEAD", "VGADICT", "VGAGRAPH", "VGAHEAD", "VSWAP",
        ] {
            fs::write(game.join(format!("{f}.WL6")), [1]).unwrap();
        }
        fs::write(
            path.join("backend/backend.sh"),
            br#"#!/bin/bash
case "$1" in
setup) echo "fixture setup" ;;
start)
  test "$#" = 17 || exit 9
  n="${17}"
  printf '%s\n' "$3" > selected-folder.txt
  echo "fixture launch in $5 mode"
  for i in {1..80}; do
    if test -f "stopped.$n"; then exit 0; fi
    sleep .025
  done
  ;;
benchmark)
  test "$#" = 17 || exit 10
  test "$6" = "--count" || exit 11
  test "${16}" = "--model" || exit 12
  printf '%s\n' "${17}" > selected-model.txt
  echo "fixture benchmark with $7 attempts"
  ;;
stop) touch "stopped.$3" ;;
esac
"#,
        )
        .unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_wolfai-launcher"))
            .args(["--no-open", "--root"])
            .arg(&path)
            .env("XDG_CONFIG_HOME", path.join("config"))
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let (host, token) = line
            .trim()
            .strip_prefix("Open WolfAI Launcher: http://")
            .unwrap()
            .split_once("/#")
            .unwrap();
        Self {
            path,
            child,
            host: host.to_owned(),
            token: token.to_owned(),
        }
    }
    fn raw(
        &self,
        method: &str,
        target: &str,
        host: &str,
        origin: Option<&str>,
        token: Option<&str>,
        body: &str,
    ) -> (u16, String) {
        let mut stream = TcpStream::connect(&self.host).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(stream, "{method} {target} HTTP/1.1\r\nHost: {host}\r\n").unwrap();
        if let Some(o) = origin {
            write!(stream, "Origin: {o}\r\n").unwrap();
        }
        if let Some(o) = token {
            write!(stream, "X-Wolf-Token: {o}\r\n").unwrap();
        }
        if method == "POST" {
            write!(
                stream,
                "Content-Length: {}\r\nContent-Type: application/json\r\n",
                body.len()
            )
            .unwrap();
        }
        write!(stream, "\r\n{body}").unwrap();
        let mut result = String::new();
        stream.read_to_string(&mut result).unwrap();
        let (head, body) = result.split_once("\r\n\r\n").unwrap();
        (
            head.split_whitespace().nth(1).unwrap().parse().unwrap(),
            body.to_string(),
        )
    }
    fn api(&self, method: &str, target: &str, body: &str) -> (u16, Value) {
        let origin = format!("http://{}", self.host);
        let (code, data) = self.raw(
            method,
            target,
            &self.host,
            Some(&origin),
            Some(&self.token),
            body,
        );
        (code, serde_json::from_str(&data).unwrap())
    }
    fn until(&self, f: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..120 {
            let (_, state) = self.api("GET", "/api/status", "");
            if f(&state) {
                return state;
            }
            sleep(Duration::from_millis(25));
        }
        panic!("timeout; {:?}", self.api("GET", "/api/status", ""));
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn session_launches_delivers_log_and_stops_without_shell_interpolation() {
    let mut f = Fixture::setup();
    assert_eq!(f.token.len(), 32);
    assert_eq!(f.raw("GET", "/", &f.host, None, None, "").0, 200);
    assert_eq!(f.raw("GET", "/app.js", &f.host, None, None, "").0, 200);
    assert_eq!(f.raw("GET", "/api/status", &f.host, None, None, "").0, 403);
    assert_eq!(
        f.raw(
            "POST",
            "/api/setup",
            &f.host,
            Some("http://malicious.invalid"),
            Some(&f.token),
            "{}"
        )
        .0,
        403
    );
    assert_eq!(
        f.raw("POST", "/api/setup", &f.host, None, Some(&f.token), "{}")
            .0,
        403
    );
    assert_eq!(
        f.raw("GET", "/", "malicious.invalid", None, None, "").0,
        403
    );
    assert_eq!(f.api("POST", "/api/setup", "{}").0, 200);
    f.until(|x| {
        x["running"].is_null()
            && x["logs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "fixture setup")
    });
    let folder = f.path.join("game data ' with spaces");
    let model = f.path.join("model weights ' with spaces.safetensors");
    fs::write(&model, [0u8]).unwrap();
    let s = json!({"folder":folder,"ai":false,"seed":23,"episode":2,"floor":5,"difficulty":1,"pace":"2","model":model});
    assert_eq!(f.api("POST", "/api/validate", &s.to_string()).0, 200);
    let (status, reply) = f.api("POST", "/api/start", &s.to_string());
    assert_eq!(status, 200, "{reply:?}");
    f.until(|x| {
        x["logs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "fixture launch in manual mode")
    });
    assert_eq!(
        fs::read_to_string(f.path.join("selected-folder.txt"))
            .unwrap()
            .trim_end(),
        folder.to_str().unwrap()
    );
    assert_eq!(f.api("POST", "/api/stop", "{}").0, 200);
    f.until(|x| x["running"].is_null());
    let mut bench = s.clone();
    bench["benchmark_count"] = json!(36);
    let (status, reply) = f.api("POST", "/api/benchmark", &bench.to_string());
    assert_eq!(status, 200, "{reply:?}");
    f.until(|x| {
        x["running"].is_null()
            && x["logs"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "fixture benchmark with 36 attempts")
    });
    assert_eq!(
        fs::read_to_string(f.path.join("selected-model.txt"))
            .unwrap()
            .trim_end(),
        model.to_str().unwrap()
    );
    assert_eq!(f.api("POST", "/api/quit", "{}").0, 200);
    for _ in 0..25 {
        if let Some(status) = f.child.try_wait().unwrap() {
            assert!(status.success());
            return;
        }
        sleep(Duration::from_millis(40));
    }
    panic!("quit did not exit");
}
