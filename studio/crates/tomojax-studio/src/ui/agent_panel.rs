//! The agent panel beside the page: the project's conversation with the person's own Claude
//! Code or Codex. Whole messages, each tool call as a row that opens to its result and
//! pictures, the actions waiting for approval, and the message box with what it refers to.
use rune::{El, Link, PillStyle, ScrollSpec, col, el, row};
use serde_json::Value;
use std::collections::HashSet;
use studio_core::agents::panel::{Item, ToolStatus};
use studio_core::agents::{Agent, Readiness};

use super::controls::*;
use super::tokens::*;
use crate::AppState;
use crate::agent::Decision;
use crate::app::agent_panel::{COMPOSER, PanelAction, Piece, Reference, known_links, pieces};

/// The panel's width, beside the page.
pub(crate) const WIDTH: f32 = 380.;

fn act(action: PanelAction) -> impl Fn(&mut AppState, &mut rune::Tx) + 'static {
    move |s, tx| s.panel(action.clone(), tx)
}

pub(crate) fn view(state: &AppState) -> El {
    let panel = &state.agent_panel;
    let mut body = col()
        .key("agent-panel")
        .role("complementary")
        .label("Agent")
        .w(WIDTH)
        .h_full()
        .min_h(0.)
        .fill(paper())
        .child(header(state))
        .child(separator());
    // Anything the agent is waiting for shows, even before the conversation has a message.
    if panel.conversation.items.is_empty() && !panel.working && panel.waiting().next().is_none() {
        body = body.child(start(state));
    } else {
        body = body.child(conversation(state));
    }
    body.child(separator()).child(composer(state))
}

fn header(state: &AppState) -> El {
    let panel = &state.agent_panel;
    let who = match panel.talking_to() {
        Some(agent) if !panel.conversation.items.is_empty() => {
            format!("{} · on your own sign-in", agent.name())
        }
        _ => "Your own Claude Code or Codex".into(),
    };
    let mut bar = row().h(52.).px(16.).gap(8.).items_center().child(
        col()
            .gap(1.)
            .grow(1.)
            .min_w(0.)
            .child(strong("Agent", 15., ink()))
            .child(label(who, 11., muted()).truncate()),
    );
    if !panel.conversation.items.is_empty() {
        bar = bar.child(
            quiet_button(
                "agent-start-over",
                "New conversation",
                false,
                act(PanelAction::StartOver),
            )
            .h(30.),
        );
    }
    bar.child(icon_button(
        "agent-close",
        "Close the agent panel",
        Icon::Close,
        true,
        act(PanelAction::Toggle),
    ))
}

/// Before the first message: which agent, and what it can do here.
fn start(state: &AppState) -> El {
    let panel = &state.agent_panel;
    let mut cards = col().gap(8.).w_full();
    for agent in [Agent::Claude, Agent::Codex] {
        let (aside, detail) = match panel.readiness.get(&agent) {
            None => ("Checking…", String::new()),
            Some(Readiness::Ready) => (
                "Signed in",
                format!(
                    "What Studio shows and the project's names go to {}.",
                    agent.provider()
                ),
            ),
            Some(Readiness::NotReady(why)) => ("Not ready", (*why).to_owned()),
        };
        cards = cards.child(radio_card(
            &format!("agent-choose-{}", agent.program()),
            agent.name(),
            aside,
            &detail,
            panel.agent == Some(agent),
            act(PanelAction::Choose(agent)),
        ));
    }
    col()
        .key("agent-start")
        .grow(1.)
        .min_h(0.)
        .w_full()
        .padding(16.)
        .gap(14.)
        .scroll(ScrollSpec {
            stick_bottom: false,
        })
        .child(
            label(
                "Ask about this project. The agent sees this window, opens scans and results, and acts in it only when you approve. It cannot run commands or change files.",
                12.5,
                ink(),
            )
            .wrap()
            .w_full(),
        )
        .child(cards)
        .child(help(
            "Studio starts the agent you have installed, on your own sign-in, and keeps the conversation with the project.",
        ))
}

fn conversation(state: &AppState) -> El {
    let panel = &state.agent_panel;
    let known = known_links(&panel.conversation);
    let mut list = col().w_full().px(16.).py(14.).gap(12.);
    let waiting: Vec<_> = panel.waiting().collect();
    for item in &panel.conversation.items {
        list = list.child(match item {
            Item::Person { text } => person(state, text, &known),
            Item::Agent { text } => message(state, text, &known),
            Item::Tool { status, name, .. } => tool(
                state,
                item,
                *status == ToolStatus::Running && name == "studio_act" && !waiting.is_empty(),
            ),
            Item::Note { text } => note(text),
        });
    }
    for approval in waiting {
        list = list.child(approval_row(approval.id, &approval.what));
    }
    if panel.working {
        let who = panel.talking_to().map_or("The agent", Agent::name);
        list = list.child(
            row()
                .key("agent-working")
                .role("status")
                .gap(8.)
                .items_center()
                .child(el().size(7., 7.).radius(3.5).fill(forest()))
                .child(label(format!("{who} is working…"), 12., muted())),
        );
    }
    let spent = spent(state);
    if !spent.is_empty() {
        list = list.child(label(spent, 11., muted()).key("agent-spent"));
    }
    col()
        .key("agent-conversation")
        .grow(1.)
        .min_h(0.)
        .w_full()
        .scroll(ScrollSpec { stick_bottom: true })
        .child(list)
}

/// What the conversation has cost so far, as the agent reports it.
fn spent(state: &AppState) -> String {
    let conversation = &state.agent_panel.conversation;
    match (conversation.cost_usd, conversation.tokens) {
        (cost, _) if cost >= 0.01 => format!("This conversation has cost ${cost:.2} so far."),
        (cost, _) if cost > 0. => "This conversation has cost less than $0.01 so far.".into(),
        (_, tokens) if tokens > 0 => format!(
            "This conversation has used {} tokens so far.",
            group(tokens)
        ),
        _ => String::new(),
    }
}

fn group(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn person(state: &AppState, text: &str, known: &HashSet<String>) -> El {
    row().w_full().child(spacer()).child(
        col()
            .max_w(WIDTH - 64.)
            .padding(10.)
            .radius(8.)
            .fill(sage())
            .child(paragraphs(state, text, known)),
    )
}

fn message(state: &AppState, text: &str, known: &HashSet<String>) -> El {
    col().w_full().child(paragraphs(state, text, known))
}

/// Text in paragraphs, with the light Markdown agents write turned into plain text and each
/// link a tool gave drawn as a chip that opens it.
fn paragraphs(state: &AppState, text: &str, known: &HashSet<String>) -> El {
    let mut out = col().gap(8.).w_full().min_w(0.);
    for block in text.split("\n\n").map(str::trim).filter(|b| !b.is_empty()) {
        let lines: Vec<String> = block.lines().map(plain).collect();
        out = out.child(paragraph(state, &lines.join("\n"), known));
    }
    out
}

/// A line without Markdown's marks: bullets as bullets, no emphasis or heading signs.
fn plain(line: &str) -> String {
    let trimmed = line.trim_start();
    let indent = &line[..line.len() - trimmed.len()];
    let line = match trimmed {
        t if t.starts_with("- ") || t.starts_with("* ") => format!("{indent}• {}", &t[2..]),
        t if t.starts_with('#') => t.trim_start_matches('#').trim_start().to_owned(),
        t => format!("{indent}{t}"),
    };
    line.replace("**", "")
}

fn paragraph(state: &AppState, text: &str, known: &HashSet<String>) -> El {
    let mut content = String::new();
    let mut chips = vec![];
    for piece in pieces(text, known) {
        match piece {
            Piece::Text(words) => content.push_str(&words.replace('`', "")),
            Piece::Link(link) => {
                let start = content.len();
                let found = state.describe_link(&link);
                match &found {
                    Ok((kind, name)) => content.push_str(&format!("{name} · {kind}")),
                    Err(why) => content.push_str(&format!("link · {why}")),
                }
                chips.push((start..content.len(), link, found.is_ok()));
            }
        }
    }
    let mut el = label(content, 12.5, ink()).wrap().w_full().min_w(0.);
    for (range, link, live) in chips {
        let style = if live {
            PillStyle::new()
                .bg(sage())
                .fg(forest())
                .ring(forest().alpha(0.3), 1.)
                .radius(5.)
        } else {
            PillStyle::new().bg(panel()).fg(muted()).radius(5.)
        };
        el = el.pill(range.clone(), style);
        if live {
            el = el.link(Link::new(range, link).help("Open in Studio"));
        }
    }
    el.on_link(|s: &mut AppState, link: &str, tx| {
        s.panel(PanelAction::OpenLink(link.to_owned()), tx)
    })
}

/// A tool call: what it was and how it went; pressed, its result and pictures. `asking`
/// says it waits for the person.
fn tool(state: &AppState, item: &Item, asking: bool) -> El {
    let Item::Tool {
        id,
        name,
        input,
        status,
        result,
        images,
    } = item
    else {
        return el();
    };
    let status = *status;
    let open = state.agent_panel.expanded.contains(id);
    let (words, tone) = match status {
        ToolStatus::Running if asking => ("Waiting for you", warning()),
        ToolStatus::Running => ("Running", muted()),
        ToolStatus::Done => ("Done", forest()),
        ToolStatus::Failed => ("Failed", error()),
        ToolStatus::Declined => ("Declined", muted()),
    };
    // A link reads as what it points at.
    let short = match input["link"].as_str().map(|l| state.describe_link(l)) {
        Some(Ok((kind, name))) => format!("{name} · {kind}"),
        _ => short_input(input),
    };
    let key = format!("agent-tool-{id}");
    let mut head = row()
        .key(key.clone())
        .role("button")
        .label(if short.is_empty() {
            format!("{}: {words}", tool_words(name))
        } else {
            format!("{} {short}: {words}", tool_words(name))
        })
        .expanded(open)
        .focusable(true)
        .focus_ring(1.5, 1., forest())
        .w_full()
        .h(30.)
        .px(8.)
        .gap(8.)
        .items_center()
        .radius(6.)
        .hover(forest().alpha(0.05))
        .on_press_tx({
            let id = id.to_owned();
            move |s: &mut AppState, tx| s.panel(PanelAction::Expand(id.clone()), tx)
        })
        .child(icon(
            if open { Icon::Down } else { Icon::Right },
            12.,
            muted(),
        ))
        .child(strong(tool_words(name), 12., ink()));
    if !short.is_empty() {
        head = head.child(
            number(short.clone(), 11., muted())
                .truncate()
                .help(short)
                .grow(1.)
                .min_w(0.),
        );
    } else {
        head = head.child(spacer());
    }
    head = head.child(label(words, 11., tone));
    let mut block = col().w_full().radius(7.).border(1., line()).child(head);
    if open {
        let mut details = col().w_full().px(10.).pb(10.).gap(8.);
        if !result.trim().is_empty() {
            details = details.child(
                col()
                    .w_full()
                    .max_h(220.)
                    .scroll(ScrollSpec {
                        stick_bottom: false,
                    })
                    .child(
                        number(result.trim(), 11., ink())
                            .wrap()
                            .w_full()
                            .min_w(0.)
                            .selectable(true),
                    ),
            );
        }
        for file in images {
            if let Some(pixels) = state.agent_panel.pictures.get(file) {
                details = details.child(el().w_full().radius(5.).pixels(pixels));
            }
        }
        block = block.child(details.key(format!("{key}-result")));
    }
    block
}

/// A tool's name as the person reads it.
fn tool_words(name: &str) -> &str {
    match name {
        "studio_snapshot" => "Read the window",
        "studio_items" => "List the project",
        "studio_open" => "Open",
        "studio_act" => "Act",
        "studio_wait" => "Wait for",
        "studio_picture" => "Look at the window",
        other => other,
    }
}

/// A tool call's arguments in a few words: their values, in order.
fn short_input(input: &Value) -> String {
    let Value::Object(fields) = input else {
        return String::new();
    };
    let words: Vec<String> = fields
        .values()
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        })
        .collect();
    let text = words.join(" · ");
    if text.chars().count() > 60 {
        format!("{}…", text.chars().take(59).collect::<String>())
    } else {
        text
    }
}

fn note(text: &str) -> El {
    row()
        .gap(8.)
        .items_start()
        .w_full()
        .child(icon(Icon::Info, 14., muted()).mt(1.))
        .child(label(text, 11.5, muted()).wrap().grow(1.).min_w(0.))
}

/// An action the agent wants to take, with the person's three answers.
fn approval_row(id: u64, what: &str) -> El {
    let decide = |decision, all| act(PanelAction::Decide { id, decision, all });
    col()
        .key(format!("agent-approval-{id}"))
        .role("group")
        .label("The agent asks to act")
        .w_full()
        .padding(12.)
        .gap(10.)
        .radius(8.)
        .fill(color([0xF3, 0xF7, 0xF1]))
        .border(1.5, forest())
        .child(label("The agent asks to:", 11., muted()))
        .child(strong(what, 12.5, ink()).wrap().w_full().min_w(0.))
        .child(
            row()
                .gap(8.)
                .w_full()
                .child(button(
                    &format!("agent-approve-{id}"),
                    "Approve",
                    true,
                    true,
                    decide(Decision::Approve, false),
                ))
                .child(button(
                    &format!("agent-decline-{id}"),
                    "Decline",
                    false,
                    true,
                    decide(Decision::Decline, false),
                )),
        )
        .child(
            quiet_button(
                &format!("agent-allow-all-{id}"),
                "Approve every action in this conversation",
                false,
                decide(Decision::Approve, true),
            )
            .h(28.)
            .px(0.),
        )
}

/// The message box: what the message refers to, the "@" picker, and Send or Stop.
fn composer(state: &AppState) -> El {
    let panel = &state.agent_panel;
    let ready = panel.talking_to().is_some_and(|a| {
        panel.readiness.get(&a) == Some(&Readiness::Ready) || !panel.conversation.items.is_empty()
    });
    let mut out = col().w_full().padding(12.).gap(8.);
    if let Some(query) = picking(&panel.draft.text) {
        out = out.child(picker(state, query));
    }
    if !panel.refers.is_empty() {
        let mut chips = row().gap(6.).flex_wrap().w_full();
        for (at, reference) in panel.refers.iter().enumerate() {
            chips = chips.child(reference_chip(at, reference));
        }
        out = out.child(chips);
    }
    let editor = rune::text_input(&panel.draft, type_style(12.5, 400.))
        .key(COMPOSER)
        .label("Message to the agent")
        .color(ink())
        .placeholder(
            "Ask about this project. Type @ to refer to a scan, result or run.",
            muted(),
        )
        .w_full()
        .min_h(44.)
        .max_lines(8)
        .on_edit(|s: &mut AppState| &mut s.agent_panel.draft)
        .on_submit(|s: &mut AppState, tx| s.panel(PanelAction::Send, tx));
    out = out.child(
        el().w_full()
            .px(10.)
            .py(8.)
            .radius(6.)
            .fill(paper())
            .border(1., line())
            .focus_within_ring(1.5, 0., forest())
            .child(editor),
    );
    if let Some(problem) = &panel.problem {
        out = out.child(
            label(problem, 11.5, error())
                .key("agent-problem")
                .role("alert")
                .wrap()
                .w_full(),
        );
    }
    let mut actions = row().gap(8.).items_center().w_full().child(
        quiet_button(
            "agent-ask-about-this",
            "Ask about this page",
            false,
            act(PanelAction::AskAboutThis),
        )
        .h(30.)
        .px(6.),
    );
    actions = actions.child(spacer());
    actions = if panel.working {
        actions.child(button("agent-stop", "Stop", false, true, act(PanelAction::Stop)).w(90.))
    } else {
        let has = !panel.draft.text.trim().is_empty() || !panel.refers.is_empty();
        actions.child(
            button(
                "agent-send",
                "Send",
                true,
                ready && has,
                act(PanelAction::Send),
            )
            .w(90.),
        )
    };
    out.child(actions)
}

/// The word after a trailing "@", while the person is choosing what to refer to.
fn picking(draft: &str) -> Option<&str> {
    let at = draft.rfind('@')?;
    let query = &draft[at + 1..];
    let starts_word = at == 0 || draft[..at].ends_with(char::is_whitespace);
    (starts_word && !query.contains(char::is_whitespace)).then_some(query)
}

fn picker(state: &AppState, query: &str) -> El {
    let found = state.referable(query);
    let mut list = col()
        .key("agent-picker")
        .role("listbox")
        .label("Refer to")
        .w_full()
        .max_h(220.)
        .padding(4.)
        .radius(8.)
        .fill(paper())
        .border(1., line())
        .shadow(8., 24., ink().alpha(0.12))
        .scroll(ScrollSpec {
            stick_bottom: false,
        });
    if found.is_empty() {
        return list
            .child(label("Nothing in the project has that name.", 12., muted()).padding(8.));
    }
    for (n, reference) in found.into_iter().take(30).enumerate() {
        list = list.child(
            row()
                .key(format!("agent-pick-{n}"))
                .role("option")
                .label(format!("{} {}", reference.kind, reference.name))
                .focusable(true)
                .focus_ring(1.5, -1., forest())
                .w_full()
                .h(30.)
                .px(8.)
                .gap(10.)
                .items_center()
                .radius(5.)
                .hover(forest().alpha(0.06))
                .child(label(reference.kind, 11., muted()).w(64.))
                .child(
                    strong(&reference.name, 12., ink())
                        .truncate()
                        .grow(1.)
                        .min_w(0.),
                )
                .on_press_tx(move |s: &mut AppState, tx| {
                    s.panel(PanelAction::Refer(reference.clone()), tx)
                }),
        );
    }
    list
}

fn reference_chip(at: usize, reference: &Reference) -> El {
    row()
        .key(format!("agent-refers-{at}"))
        .h(26.)
        .pl(9.)
        .pr(3.)
        .gap(4.)
        .items_center()
        .radius(13.)
        .fill(sage())
        .border(1., forest().alpha(0.3))
        .max_w(WIDTH - 40.)
        .child(
            label(
                format!("{} · {}", reference.name, reference.kind),
                11.5,
                forest(),
            )
            .truncate()
            .min_w(0.),
        )
        .child(
            tinted_icon_button(
                &format!("agent-unrefer-{at}"),
                &format!("Do not refer to {}", reference.name),
                Icon::Close,
                true,
                forest(),
                act(PanelAction::Unrefer(at)),
            )
            .size(22., 22.),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picker_opens_on_a_word_that_starts_with_at() {
        assert_eq!(picking("look at @auto"), Some("auto"));
        assert_eq!(picking("@"), Some(""));
        assert_eq!(picking("mail me@home"), None);
        assert_eq!(picking("look at @auto and"), None);
    }

    #[test]
    fn markdown_reads_as_plain_text() {
        assert_eq!(plain("- **Automatic** is best"), "• Automatic is best");
        assert_eq!(plain("## Results"), "Results");
        assert_eq!(group(1234567), "1,234,567");
    }
}
