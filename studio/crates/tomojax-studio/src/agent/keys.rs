//! Key names as people write them, `enter` or `mod+k`, as the key events a keyboard sends.
//! `mod` is the key Studio's shortcuts are written with: ⌘ on macOS and Ctrl elsewhere.
use rune::{Key, KeyEvent, Mods};

pub(crate) fn parse(chord: &str) -> Result<KeyEvent, String> {
    let mut mods = Mods::default();
    let parts: Vec<&str> = chord.split('+').map(str::trim).collect();
    let (name, held) = parts
        .split_last()
        .filter(|(name, _)| !name.is_empty())
        .ok_or_else(|| format!("\"{chord}\" names no key."))?;
    for m in held {
        match m.to_lowercase().as_str() {
            "shift" => mods.shift = true,
            "mod" if cfg!(target_os = "macos") => {
                mods.cmd = true;
                mods.logo = true;
            }
            "mod" => {
                mods.cmd = true;
                mods.ctrl = true;
            }
            "alt" | "option" => mods.alt = true,
            "ctrl" | "control" => {
                mods.ctrl = true;
                mods.cmd |= !cfg!(target_os = "macos");
            }
            "cmd" | "command" | "super" | "meta" => {
                mods.cmd = true;
                mods.logo |= cfg!(target_os = "macos");
            }
            other => return Err(format!("\"{other}\" is not a modifier key.")),
        }
    }
    let lower = name.to_lowercase();
    let key = match lower.as_str() {
        "enter" | "return" => Key::Enter,
        "escape" | "esc" => Key::Escape,
        "tab" => Key::Tab,
        "backspace" => Key::Backspace,
        "delete" => Key::Delete,
        "up" => Key::Up,
        "down" => Key::Down,
        "left" => Key::Left,
        "right" => Key::Right,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" | "page_up" => Key::PageUp,
        "pagedown" | "page_down" => Key::PageDown,
        "space" => Key::Text(" ".into()),
        f if f.len() > 1
            && f.starts_with('f')
            && f[1..].parse::<u8>().is_ok_and(|n| (1..=24).contains(&n)) =>
        {
            Key::Function(f[1..].parse().unwrap_or(1))
        }
        _ if name.chars().count() == 1 => {
            let c = name.chars().next().unwrap_or(' ');
            if mods.cmd {
                Key::Command(c.to_ascii_lowercase())
            } else if mods.shift {
                // A letter key types its capital while Shift is held, else its small letter.
                Key::Text(c.to_ascii_uppercase().to_string())
            } else {
                Key::Text(c.to_ascii_lowercase().to_string())
            }
        }
        _ => return Err(format!("\"{name}\" is not a key Studio knows.")),
    };
    Ok(KeyEvent { key, mods })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chords_read_as_a_keyboard_sends_them() {
        assert_eq!(parse("enter").unwrap().key, Key::Enter);
        // Studio's shortcuts: ⌘K on macOS, Ctrl+K elsewhere.
        let e = parse("mod+K").unwrap();
        assert_eq!(e.key, Key::Command('k'));
        assert!(e.mods.cmd);
        assert_eq!(e.mods.logo, cfg!(target_os = "macos"));
        assert_eq!(e.mods.ctrl, !cfg!(target_os = "macos"));
        // Ctrl is the command key off macOS; on a Mac it is Control, which types the letter.
        let e = parse("Ctrl+K").unwrap();
        assert!(e.mods.ctrl);
        if cfg!(target_os = "macos") {
            assert_eq!(e.key, Key::Text("k".into()));
            assert!(!e.mods.cmd);
        } else {
            assert_eq!(e.key, Key::Command('k'));
        }
        assert_eq!(parse("cmd+k").unwrap().key, Key::Command('k'));
        let e = parse("shift+f5").unwrap();
        assert_eq!(e.key, Key::Function(5));
        assert!(e.mods.shift);
        assert_eq!(parse("a").unwrap().key, Key::Text("a".into()));
        assert_eq!(parse("A").unwrap().key, Key::Text("a".into()));
        assert_eq!(parse("shift+a").unwrap().key, Key::Text("A".into()));
        assert!(parse("hyper+x").is_err());
        assert!(parse("").is_err());
        assert!(parse("warp").is_err());
    }
}
