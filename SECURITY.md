# Handling data safely

Only the blank `.env.example` template belongs in a release. Keep your `.env` private. Use `chmod 600 .env` on Linux, and keep it outside the dataset and shared folders. You can reference a protected key file instead of putting an API key in `.env`. If you share an environment file or credential by mistake, rotate the affected keys.

Use `lora-dataset plugin-env` to inspect the variable names used by enabled plugins. This command does not run plugin code or print configured values. Merge only missing entries into your private `.env`. Keep plugin-specific `.env.example` files blank. Review each package's `plugin.toml`, tool definitions and code. Check `env`, `headers_env` and any legacy `context_arguments` or `image_arguments`. Grant only the credentials and data the plugin needs.

Work on copies. Keep the dataset root, local model credentials, downloaded weights and generated agent files outside version control. The CLI moves managed originals and can remove superseded derivatives after a policy change. Use `import` with a separate read-only source and inspect `run --dry-run` first.

The primary model receives images during visual tasks. Tool references such as `image_…` are local to one agent session. **Calling a tool can send the actual pixels to its provider.** The host resolves references before calling a tool. A crop session can still access the full scene, target details, annotations and scene description. Check each provider's destination and input types. Selecting fewer `return_fields` limits what comes back to the agent and does not restrict what leaves the machine.

The bundled `image-ops` package works on local analysis images. Generic typed Python, HTTP and MCP tools can receive PNG images. Segmentation and vision review use JPEGs. These encoded inputs have a longest edge of up to 896 px. A vision review request can send one to four images and a prompt to a separate service. Give each service its own environment prefix and credentials. The vision plugin does not inherit the primary model's key.

Local Python functions receive basic system variables and explicitly mapped environment values. Local scripts and stdio tools still run with the current user's file and network permissions. Only install trusted packages. Protect the dataset's `plugins/` and `agent/` directories against unauthorized writes. Initialization preserves existing plugin directories.

Intermediate tool images are represented by references in traces. Treat SQLite records, JSON traces and plugin logs as sensitive. They can contain text, filenames, prompts, tool results and model replies. A provider can retain its inputs or echo private information in a text output. Review its logging and retention policy before enabling it.

Do not post real images, API keys, private URLs or raw databases in issues. For sensitive reports, use the repository's private security advisory channel if enabled, or contact the maintainer privately.
