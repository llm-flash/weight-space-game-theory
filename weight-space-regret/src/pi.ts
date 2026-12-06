import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createAgentSession, ModelRuntime, SessionManager, SettingsManager, DefaultResourceLoader } from "@earendil-works/pi-coding-agent";

export async function createRuntime() {
  const key = process.env.OPENROUTER_API_KEY?.trim();
  if (!key) throw new Error("Set OPENROUTER_API_KEY in your environment or local .env for --live.");
  const dir = await mkdtemp(join(tmpdir(), "pi-regret-auth-"));
  try {
    const runtime = await ModelRuntime.create({
      authPath: join(dir, "auth.json"), modelsStorePath: join(dir, "models-store.json"),
      modelsPath: null, refreshOnCreate: false,
    });
    await runtime.setRuntimeApiKey("openrouter", key);
    return { runtime, dispose: () => rm(dir, { recursive: true, force: true }) };
  } catch (error) {
    await rm(dir, { recursive: true, force: true });
    throw error;
  }
}

export async function createIsolatedSession(runtime: ModelRuntime, modelId: string) {
  const model = runtime.getModel("openrouter", modelId);
  if (!model) throw new Error(`Unknown OpenRouter model in the bundled Pi catalog: ${modelId}`);
  const cwd = await mkdtemp(join(tmpdir(), "pi-regret-"));
  const settingsManager = SettingsManager.inMemory();
  try {
    const resourceLoader = new DefaultResourceLoader({
      cwd, agentDir: cwd, settingsManager,
      noExtensions: true, noSkills: true, noPromptTemplates: true,
      noThemes: true, noContextFiles: true,
      systemPrompt: "You are a policy designer for a simulated game. Follow the requested JSON schema.",
      appendSystemPromptOverride: () => [],
    });
    await resourceLoader.reload();
    if (resourceLoader.getExtensions().extensions.length || resourceLoader.getAgentsFiles().agentsFiles.length) {
      throw new Error("Pi loaded unexpected resources");
    }
    const { session } = await createAgentSession({
      cwd, agentDir: cwd, modelRuntime: runtime, model, tools: [],
      sessionManager: SessionManager.inMemory(cwd), resourceLoader,
      settingsManager, thinkingLevel: "off",
    });
    session.setAutoRetryEnabled(false);
    if (session.getActiveToolNames().length || session.messages.length) {
      session.dispose();
      throw new Error("Pi session was not empty and tool-free");
    }
    return { session, async dispose() { session.dispose(); await rm(cwd, { recursive: true, force: true }); } };
  } catch (error) {
    await rm(cwd, { recursive: true, force: true });
    throw error;
  }
}

export async function ask(runtime: ModelRuntime, model: string, prompt: string) {
  const agent = await createIsolatedSession(runtime, model);
  const timeout = setTimeout(() => void agent.session.abort().catch(() => {}), 90_000);
  try {
    await agent.session.prompt(prompt, { expandPromptTemplates: false });
    const last = agent.session.messages.findLast(message => message.role === "assistant");
    if (!last || last.role !== "assistant") throw new Error("Pi returned no assistant message");
    return {
      text: agent.session.getLastAssistantText() ?? "",
      stopReason: last.stopReason, usage: last.usage,
      error: last.errorMessage?.replaceAll(process.env.OPENROUTER_API_KEY?.trim() || "\u0000", "[redacted]"),
    };
  } finally {
    clearTimeout(timeout);
    await agent.dispose();
  }
}
