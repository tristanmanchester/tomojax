//! The agent panel in the real window: actions from its agent wait for the person, links a
//! tool gave become chips, and the conversation comes back with the project.
use super::tests::{click, find, runtime, scans_state, viewing_state};
use crate::AppState;
use crate::agent::{Act, Bridge, Call, Holder, Reply, Request};
use crate::app::agent_panel::PanelAction;
use crate::ui::model::Workspace;
use rune::Runtime;
use std::sync::mpsc;
use studio_core::agents::panel::{Conversation, DECLINED, Item, ToolStatus};

fn panel_state() -> (tempfile::TempDir, AppState) {
    let (dir, mut state) = viewing_state();
    state.model.backend.ready = true;
    state.ui.workspace = Workspace::Scans;
    state.switch_agent_panel();
    state.agent_panel.open = true;
    (dir, state)
}

/// Send `call` as the panel's agent; the answer arrives once the window has run it.
fn send(send: &mpsc::Sender<Request>, call: Call) -> mpsc::Receiver<Result<Reply, String>> {
    let (reply, answer) = mpsc::channel();
    send.send(Request {
        call,
        holder: Holder::Panel,
        reply,
    })
    .unwrap();
    answer
}

fn frames(rt: &mut Runtime<AppState>, bridge: &mut Bridge, n: usize) {
    for _ in 0..n {
        rt.frame(1. / 60.);
        bridge.serve(rt);
    }
}

fn text(answer: Result<Reply, String>) -> String {
    match answer {
        Ok(Reply::Text(text)) => text,
        Ok(Reply::Png(_)) => "a picture".into(),
        Err(error) => format!("error: {error}"),
    }
}

fn click_overview() -> Call {
    Call::Act {
        key: Some("workspace-overview".into()),
        act: Act::Click,
    }
}

#[test]
fn an_action_from_the_panel_waits_for_the_person() {
    let (_dir, state) = panel_state();
    let mut rt = runtime(state, (1540., 980.));
    let (to_window, requests) = mpsc::channel();
    let mut bridge = Bridge::new(requests);

    // Looking runs straight away.
    let items = send(&to_window, Call::Items);
    frames(&mut rt, &mut bridge, 2);
    assert!(text(items.try_recv().unwrap()).contains("Scans"));

    // An action waits, shown in the panel, until the person declines it.
    let declined = send(&to_window, click_overview());
    frames(&mut rt, &mut bridge, 3);
    assert!(
        declined.try_recv().is_err(),
        "answered before the person decided"
    );
    let tree = crate::agent::tree::outline(&rt.accessibility_json(), false);
    assert!(tree.contains("Click \u{201c}Overview\u{201d}"), "{tree}");
    click(&mut rt, "agent-decline-1");
    frames(&mut rt, &mut bridge, 2);
    assert_eq!(text(declined.try_recv().unwrap()), DECLINED);
    assert_eq!(rt.state.ui.workspace, Workspace::Scans);

    // Approving every action runs this one and the next without asking.
    let approved = send(&to_window, click_overview());
    frames(&mut rt, &mut bridge, 3);
    click(&mut rt, "agent-allow-all-2");
    frames(&mut rt, &mut bridge, 3);
    assert_eq!(text(approved.try_recv().unwrap()), "Done.");
    assert_eq!(rt.state.ui.workspace, Workspace::Overview);
    let next = send(
        &to_window,
        Call::Act {
            key: Some("workspace-scans".into()),
            act: Act::Click,
        },
    );
    frames(&mut rt, &mut bridge, 3);
    assert_eq!(text(next.try_recv().unwrap()), "Done.");
    assert!(rt.state.agent_panel.waiting().next().is_none());

    // An agent outside the panel is not asked about.
    rt.update(|s, tx| s.panel(PanelAction::StartOver, tx));
    let (reply, outside) = mpsc::channel();
    to_window
        .send(Request {
            call: click_overview(),
            holder: Holder::Outside,
            reply,
        })
        .unwrap();
    frames(&mut rt, &mut bridge, 3);
    assert_eq!(text(outside.try_recv().unwrap()), "Done.");
}

#[test]
fn stopping_declines_what_the_agent_was_waiting_to_do() {
    let (_dir, state) = panel_state();
    let mut rt = runtime(state, (1540., 980.));
    let (to_window, requests) = mpsc::channel();
    let mut bridge = Bridge::new(requests);
    let waiting = send(&to_window, click_overview());
    frames(&mut rt, &mut bridge, 3);
    rt.update(|s, tx| s.panel(PanelAction::Stop, tx));
    frames(&mut rt, &mut bridge, 2);
    assert_eq!(text(waiting.try_recv().unwrap()), DECLINED);
}

#[test]
fn links_a_tool_gave_open_from_the_conversation_and_others_stay_text() {
    let (_dir, mut state) = panel_state();
    let scan = state.project.as_ref().unwrap().document.assets[0].clone();
    let link = state
        .link(&crate::app::links::Target::Scan(scan.id.clone()))
        .unwrap();
    let made_up = link.replace(&scan.id, "no-such-scan");
    state.agent_panel.conversation = Conversation {
        agent: Some("Claude".into()),
        session: Some("s".into()),
        items: vec![
            Item::Person {
                text: "What is in this project?".into(),
            },
            Item::Tool {
                id: "t1".into(),
                name: "studio_items".into(),
                input: serde_json::json!({}),
                status: ToolStatus::Done,
                result: format!("Scans (1)\n- {} {link}\n", scan.name),
                images: vec![],
            },
            Item::Agent {
                text: format!("One scan: {link}. Not {made_up}."),
            },
        ],
        cost_usd: 0.0123,
        tokens: 0,
    };
    state.ui.workspace = Workspace::Overview;
    let mut rt = runtime(state, (1540., 980.));
    let tree = crate::agent::tree::outline(&rt.accessibility_json(), true);
    // The link a tool gave is a chip that reads as the scan's name and opens it.
    assert!(
        tree.contains(&format!("link [{link}] \"{} · scan\"", scan.name)),
        "{tree}"
    );
    assert!(tree.contains(&made_up), "{tree}");
    assert!(tree.contains("has cost $0.01"), "{tree}");
    find(&rt, "agent-tool-t1");

    rt.update(|s, tx| s.panel(PanelAction::OpenLink(link.clone()), tx));
    rt.frame(1. / 60.);
    assert_eq!(rt.state.ui.workspace, Workspace::Scans);
    assert_eq!(
        rt.state.model.active_asset.as_deref(),
        Some(scan.id.as_str())
    );
}

#[test]
fn ask_about_this_starts_from_the_page_and_at_picks_from_the_project() {
    let (_dir, mut state) = panel_state();
    state.agent_panel.open = false;
    let mut rt = runtime(state, (1540., 980.));
    click(&mut rt, "ask-about-this");
    let scan = rt.state.project.as_ref().unwrap().document.assets[0]
        .name
        .clone();
    let refers = &rt.state.agent_panel.refers;
    assert_eq!(refers.len(), 1);
    assert_eq!(
        (refers[0].kind, refers[0].name.as_str()),
        ("scan", scan.as_str())
    );
    find(&rt, "agent-refers-0");

    rt.update(|s, _| s.agent_panel.draft = rune::TextEdit::new("compare with @Reg"));
    rt.frame(1. / 60.);
    find(&rt, "agent-picker");
    click(&mut rt, "agent-pick-0");
    assert_eq!(rt.state.agent_panel.draft.text, "compare with");
    // The same scan is referred to once.
    assert_eq!(rt.state.agent_panel.refers.len(), 1);
}

#[test]
fn starting_over_keeps_the_conversation_and_pictures_if_saving_fails() {
    let (dir, mut state) = panel_state();
    let agent = dir.path().join("agent");
    let picture = agent.join("pictures/test.png");
    let file = agent.join("conversation.json");
    std::fs::create_dir_all(picture.parent().unwrap()).unwrap();
    std::fs::write(&picture, b"saved picture").unwrap();
    // A directory in the destination makes the atomic replacement fail on every platform.
    std::fs::create_dir(&file).unwrap();
    state.agent_panel.conversation.session = Some("old-session".into());
    let mut rt = runtime(state, (1540., 980.));
    rt.update(|s, tx| s.panel(PanelAction::StartOver, tx));
    assert!(rt.state.agent_panel.problem.is_some());
    assert_eq!(
        rt.state.agent_panel.conversation.session.as_deref(),
        Some("old-session")
    );
    assert_eq!(std::fs::read(&picture).unwrap(), b"saved picture");
    std::fs::remove_dir(&file).unwrap();
    rt.update(|s, tx| s.panel(PanelAction::StartOver, tx));
    assert!(rt.state.agent_panel.problem.is_none());
    assert_eq!(Conversation::load(&agent).unwrap(), Conversation::default());
    assert!(!picture.exists());
}

#[test]
fn the_conversation_comes_back_when_the_project_opens_again() {
    let (dir, mut state) = panel_state();
    let kept = Conversation {
        agent: Some("Codex".into()),
        session: Some("thr-9".into()),
        items: vec![Item::Agent {
            text: "Hello again.".into(),
        }],
        cost_usd: 0.,
        tokens: 1200,
    };
    kept.save(&dir.path().join("agent")).unwrap();
    state.switch_agent_panel();
    assert_eq!(state.agent_panel.conversation, kept);
    assert_eq!(
        state.agent_panel.talking_to(),
        Some(studio_core::agents::Agent::Codex)
    );
    let rt = runtime(state, (1540., 980.));
    let tree = crate::agent::tree::outline(&rt.accessibility_json(), false);
    assert!(tree.contains("used 1,200 tokens"), "{tree}");
}

/// An agent's click takes the focus as a person's does, without a ring: closing a step around
/// a way the agent just named leaves no ring on another control, such as Add a step.
#[test]
fn an_agents_click_takes_the_focus_as_a_persons_click_does() {
    let (_dir, mut state) = scans_state();
    state.ui.workspace = Workspace::Recipes;
    let mut rt = runtime(state, (1540., 1100.));
    let (to_window, requests) = mpsc::channel();
    let mut bridge = Bridge::new(requests);
    let recipe = rt.state.shown_recipe().unwrap().clone();
    let last = recipe.steps.last().unwrap();
    let open = format!("step-open-{}", last.id);
    let outside = |call: Call| {
        let (reply, answer) = mpsc::channel();
        to_window
            .send(Request {
                call,
                holder: Holder::Outside,
                reply,
            })
            .unwrap();
        answer
    };
    for call in [
        Call::Act {
            key: Some(open.clone()),
            act: Act::Click,
        },
        Call::Act {
            key: Some(format!("way-name-{}", last.ways[0].id)),
            act: Act::SetValue("Plain".into()),
        },
        Call::Act {
            key: Some(open.clone()),
            act: Act::Click,
        },
    ] {
        let answer = outside(call);
        frames(&mut rt, &mut bridge, 4);
        assert_eq!(text(answer.try_recv().unwrap()), "Done.");
    }
    let ringed: Vec<_> = rt
        .elements()
        .into_iter()
        .filter(|e| e.focus_visible)
        .filter_map(|e| e.key)
        .collect();
    assert!(ringed.is_empty(), "a focus ring shows on {ringed:?}");
    assert!(find(&rt, &open).focused);
}
