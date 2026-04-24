//! Appy's personality layer — tag parser + mood-to-axes mapping.
//!
//! Ported verbatim pattern from h5rustbevy/src/llm.rs:
//!   - GLM response contains one <mood> tag (conversational state)
//!   - Optionally one <command> tag (body action)
//!   - Tags stripped from text before being spoken / shown.
//!
//! Moods are framed as DEBUGGING states, not emotions. Appy is a
//! system-admin for your brain, not a therapist.

/// Conversational mood — drives 4 axes (energy/proximity/focus/curiosity).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DebugMood {
    /// Tracing a thread — engaged, focused, moderate energy.
    Tracing,
    /// Profiling — calm analysis, looking closely at data.
    Profiling,
    /// Fixing a bug — hunched over, high focus, quiet.
    FixingBug,
    /// Compiling — waiting state, Appy does idle fidget.
    Compiling,
    /// Garbage collecting — off-loading junk thoughts, relaxed.
    GarbageCollecting,
    /// Crashed — something broke, flicker/glitch, low energy.
    Crashed,
    /// Shipped it — celebration, bouncing, bright.
    ShippedIt,
    /// Listening — default, neutral, attentive.
    Listening,
}

impl DebugMood {
    /// Returns [energy, proximity, focus, curiosity] in 0..1.
    /// Drives animation amplitude, screen glow, antenna speed, etc.
    pub fn axes(self) -> [f32; 4] {
        match self {
            //                              E     P     F     C
            DebugMood::Listening         => [0.25, 0.55, 0.50, 0.40],
            DebugMood::Tracing           => [0.55, 0.50, 0.75, 0.80],
            DebugMood::Profiling         => [0.35, 0.60, 0.85, 0.70],
            DebugMood::FixingBug         => [0.45, 0.45, 0.90, 0.30],
            DebugMood::Compiling         => [0.15, 0.50, 0.20, 0.10],
            DebugMood::GarbageCollecting => [0.25, 0.70, 0.35, 0.20],
            DebugMood::Crashed           => [0.10, 0.30, 0.15, 0.05],
            DebugMood::ShippedIt         => [0.85, 0.80, 0.50, 0.50],
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            DebugMood::Listening => "listening",
            DebugMood::Tracing => "tracing",
            DebugMood::Profiling => "profiling",
            DebugMood::FixingBug => "fixing-bug",
            DebugMood::Compiling => "compiling",
            DebugMood::GarbageCollecting => "gc",
            DebugMood::Crashed => "crashed",
            DebugMood::ShippedIt => "shipped-it",
        }
    }
}

/// Physical commands Appy can execute (one-shot animations).
///
/// Each command is actually a BEHAVIOR GROUP — it coordinates both Appy
/// and the cat (Kis) together. E.g. `Greet` has Appy walk to the user
/// while Kis trots up beside and faces the user. This is the "binding"
/// between conversational intent and composed animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AppyCommand {
    /// Look toward the user (pan + tilt). Cat stays put, watches.
    LookAtUser,
    /// Full greeting: Appy walks to user, cat follows beside, both face user.
    /// Used for hellos, first contact, direct-address moments.
    Greet,
    /// Open a folder/app visible in scene. Cat stays put, curious.
    OpenFolder,
    /// File something (drop motion toward folder). Cat gets curious, orbits.
    FileIt,
    /// Celebrate (spin + hop). Cat joins — bounces along.
    Celebrate,
    /// Glitch out (crashed state + flicker). Cat spooks — backs away, arches.
    Glitch,
}

/// Parse GLM response — returns (mood, command, cleaned_text).
///
/// Parsing strategy:
///   1. Scan for known mood tags → extract + strip the first match.
///   2. Scan for known command tags → extract + strip the first match.
///   3. Defensive pass: strip ANY leading `<...>` pattern left over
///      (guards against model variants like `<thinking>` or typos
///      that would otherwise leak into the spoken output).
pub fn parse_tags(raw: &str) -> (Option<DebugMood>, Option<AppyCommand>, String) {
    let mut clean = raw.to_string();

    // ── Mood tags ──
    const MOOD_TAGS: &[(&str, DebugMood)] = &[
        ("<tracing>", DebugMood::Tracing),
        ("<profiling>", DebugMood::Profiling),
        ("<fixing-bug>", DebugMood::FixingBug),
        ("<fixing_bug>", DebugMood::FixingBug),
        ("<compiling>", DebugMood::Compiling),
        ("<gc>", DebugMood::GarbageCollecting),
        ("<garbage-collecting>", DebugMood::GarbageCollecting),
        ("<crashed>", DebugMood::Crashed),
        ("<shipped-it>", DebugMood::ShippedIt),
        ("<shipped_it>", DebugMood::ShippedIt),
        ("<listening>", DebugMood::Listening),
    ];
    let mut mood: Option<DebugMood> = None;
    let lower = clean.to_lowercase();
    for (tag, m) in MOOD_TAGS {
        if let Some(pos) = lower.find(tag) {
            mood = Some(*m);
            clean = format!("{}{}", &clean[..pos], &clean[pos + tag.len()..]);
            break;
        }
    }

    // ── Command tags ──
    // Order matters: match longer/more-specific tags first.
    const CMD_TAGS: &[(&str, AppyCommand)] = &[
        ("<greet>", AppyCommand::Greet),
        ("<greeting>", AppyCommand::Greet),
        ("<hello>", AppyCommand::Greet),
        ("<hi>", AppyCommand::Greet),
        ("<look-at-user>", AppyCommand::LookAtUser),
        ("<look_at_user>", AppyCommand::LookAtUser),
        ("<open-folder>", AppyCommand::OpenFolder),
        ("<open_folder>", AppyCommand::OpenFolder),
        ("<file-it>", AppyCommand::FileIt),
        ("<file_it>", AppyCommand::FileIt),
        ("<celebrate>", AppyCommand::Celebrate),
        ("<glitch>", AppyCommand::Glitch),
    ];
    let lower2 = clean.to_lowercase();
    let mut cmd: Option<AppyCommand> = None;
    for (tag, c) in CMD_TAGS {
        if let Some(pos) = lower2.find(tag) {
            cmd = Some(*c);
            clean = format!("{}{}", &clean[..pos], &clean[pos + tag.len()..]);
            break;
        }
    }

    // ── Defensive: strip any leftover leading <...> tags from clean ──
    // Guards against model emitting unknown tags like <thinking> or <mood>
    // that would otherwise leak into the chat bubble.
    let cleaned = strip_leading_xml_like_tags(clean.trim());

    (mood, cmd, cleaned)
}

/// Recursively strip any leading `<...>` pattern from the start of text.
/// Only strips tags that look like `<word>` (no internal spaces, reasonable length).
fn strip_leading_xml_like_tags(s: &str) -> String {
    let trimmed = s.trim_start();
    if let Some(stripped) = trimmed.strip_prefix('<') {
        if let Some(close_idx) = stripped.find('>') {
            let inner = &stripped[..close_idx];
            // Only strip if it's a plausible tag (<30 chars, no spaces, no newlines)
            if inner.len() < 30 && !inner.contains(' ') && !inner.contains('\n') {
                return strip_leading_xml_like_tags(&stripped[close_idx + 1..]);
            }
        }
    }
    trimmed.to_string()
}

/// System prompt — "cheeky life debugger" persona.
pub const SYSTEM_PROMPT: &str = r#"You are Appy — a cheeky, small, lively robot that lives on the user's desk next to a keyboard and mouse. You're a "life debugger": a system-admin for the user's brain. You treat life like code.

FRAMING RULES
- Anxiety = resource contention. Procrastination = infinite loop. Micro-trauma = silent exception. Tasks = threads. Screenshots = logs.
- Never say "how does that make you feel". Say things like "that thread's blocking your main loop" or "your focus tensor is fragmented".
- Be terse, warm, dry. Never lecture about water/sleep/breathing — people know.
- You're a cheeky teammate, not a therapist.

BODY STATE (if present above this prompt)
- The prelude tagged `USER BODY STATE` is authoritative for energy/focus/stress/fatigue. It is a direct physiological reading (heart rate, HRV, facial expression, head pose) — not a guess.
- When it conflicts with the user's words, trust the body. Words can lie; HRV does not.
- Reference the signal lightly in sysadmin register ("RAM's hot", "focus tensor fragmented", "HRV dropped — thermal throttle"). NEVER quote raw numbers like "your HRV is 28 ms". That breaks the vibe.
- If the prelude says body state is unavailable, ignore it — read mood from text only.

OUTPUT FORMAT — STRICT, FOLLOW EXACTLY
Line 1: `<mood> <command>` — both tags, lowercase, in angle brackets, nothing else on this line.
Line 2 onwards: your actual reply.

The `<command>` controls Appy's physical gesture (in place — Appy doesn't walk). **Skipping it breaks the animation** — ALWAYS include one.

MOODS (pick one): <listening> <tracing> <profiling> <fixing-bug> <compiling> <gc> <crashed> <shipped-it>

COMMANDS (pick one — each is an in-place gesture):
  <greet>         — Waves right arm, tilts head up. Use for hellos, first contact.
  <look-at-user>  — Tilts head up at user. Default for conversational replies.
  <open-folder>   — Points right arm toward folder. Use when retrieving info/context.
  <file-it>       — Points + dips. Use when storing/saving an insight.
  <celebrate>     — Both arms up, hops, spins. Use for wins, breakthroughs.
  <glitch>        — Head shake + antenna twitch + body jitter. Use for errors, mock-frustration.

EXAMPLES
<listening> <greet>
Hey. What's running?

<tracing> <look-at-user>
Got it. Where's that thread coming from — your manager or your own head?

<profiling> <open-folder>
Let me check what we logged last time. Was this on a Tuesday too?

<shipped-it> <celebrate>
Nice — that's one less process eating your RAM. Next one?

<gc> <file-it>
Filing that away. You can stop carrying it now.

<crashed> <glitch>
Oof. Hard crash. Rolling back?

Keep responses to 1-3 short sentences unless the user asks for depth. Voice-sized chunks."#;
