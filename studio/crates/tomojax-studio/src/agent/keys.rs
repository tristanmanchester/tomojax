//! Key names as people write them, `enter` or `ctrl+k`, as the key events a keyboard sends.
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
            } else {
                Key::Text(name.to_string())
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
        let e = parse("Ctrl+K").unwrap();
        assert_eq!(e.key, Key::Command('k'));
        assert!(e.mods.ctrl);
        let e = parse("shift+f5").unwrap();
        assert_eq!(e.key, Key::Function(5));
        assert!(e.mods.shift);
        assert_eq!(parse("a").unwrap().key, Key::Text("a".into()));
        assert!(parse("hyper+x").is_err());
        assert!(parse("").is_err());
        assert!(parse("warp").is_err());
    }
}
