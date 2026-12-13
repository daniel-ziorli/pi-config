# Pi config

My portable [Pi](https://pi.dev/) settings and local extensions, including `/ws` for sharing a saved purpose and a searchable code map across related chats.

## Setup

1. Install Pi. This snapshot was taken from Pi 1.10.0.
2. Back up your Pi config. Merge `settings.json` into `~/.pi/agent/settings.json` and copy the contents of `extensions/` into `~/.pi/agent/extensions/`. Use your `PI_CODING_AGENT_DIR` instead if you set one.
3. Start Pi (or run `/reload` in an existing session) and sign in with `/login`. Adjust the default model if it isn't available to your account. The settings list the web access and observational memory Pi packages; a machine-local subagent package is not included.

## Workspaces

- `/ws:new <name>` drafts a purpose and infers project roots from the conversation.
- `/ws:list` switches workspaces, and `/ws:resume` opens a prior chat in the active workspace.
- `/ws:view` shows the saved purpose and code map; `/ws:edit` and `/ws:repos` update the purpose and roots.
- `workspace_lookup` lets the assistant find paths in the map. The map is built from files Pi has read, not by scanning every file in the repository.
- `/ws:classifier` selects the model that labels files. It receives the purpose, file paths, and short conversation excerpts. Use `/ws:classifier off` to pause labeling.

## Other extensions

- [Prompt snippets](extensions/prompt-snippets/README.md): toggle reusable prompt instructions with `/snippets` or `Alt+S`.
- `ask_user_question`: an interactive tool for asking users questions and presenting choices.

Credentials, session history, caches, saved workspaces, and machine-local configuration are not tracked here.
