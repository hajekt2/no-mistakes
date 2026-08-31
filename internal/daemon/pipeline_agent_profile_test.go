package daemon

import (
	"bytes"
	"context"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/kunchenguid/no-mistakes/internal/agent"
	"github.com/kunchenguid/no-mistakes/internal/agentcfg"
	"github.com/kunchenguid/no-mistakes/internal/config"
	"github.com/kunchenguid/no-mistakes/internal/runenv"
	"github.com/kunchenguid/no-mistakes/internal/types"
)

// captureDaemonWarnings swaps in a warning-level handler over the returned
// buffer for the duration of the test.
func captureDaemonWarnings(t *testing.T) *bytes.Buffer {
	t.Helper()
	var logs bytes.Buffer
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.NewTextHandler(&logs, &slog.HandlerOptions{Level: slog.LevelWarn})))
	t.Cleanup(func() { slog.SetDefault(previous) })
	return &logs
}

// containsDaemonWarningText also checks the TextHandler representation of a
// quoted Windows path. TextHandler escapes backslashes when the surrounding
// warning value contains spaces, as the settings-source suffix does.
func containsDaemonWarningText(logs *bytes.Buffer, want string) bool {
	text := logs.String()
	return strings.Contains(text, want) || strings.Contains(text, strings.ReplaceAll(want, `\`, `\\`))
}

func writePiCatalogStub(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if runtime.GOOS == "windows" {
		path := filepath.Join(dir, "pi.cmd")
		script := "@echo off\r\necho provider model context max-out thinking images\r\necho openrouter z-ai/glm-5.3 1M 128K yes no\r\necho %* | findstr /c:\"--model openrouter/z-ai/glm-5.3\" >nul\r\nif not errorlevel 1 exit /b 0\r\necho Error: Model \"stub\" not found. Use --list-models to see available models. 1>&2\r\nexit /b 1\r\n"
		if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}
		return path
	}
	path := filepath.Join(dir, "pi")
	script := `#!/bin/sh
# Serves pi's catalogue for --list-models, then emulates the resolver contract
# for an explicit --model: exit 0 when the pattern resolves, 1 with pi's
# not-found error on stderr when it does not.
printf '%s\n' 'provider model context max-out thinking images'
printf '%s\n' 'openrouter z-ai/glm-5.3 1M 128K yes no'
model=
prev=
for a in "$@"; do
	[ "$prev" = "--model" ] && model="$a"
	prev="$a"
done
case "$model" in
	""|openrouter/z-ai/glm-5.3)
		exit 0
		;;
	*)
		printf 'Error: Model "%s" not found. Use --list-models to see available models.\n' "$model" >&2
		exit 1
		;;
esac
`
	if err := os.WriteFile(path, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return path
}

// TestNewPipelineAgent_ThreadsTheAgentProfile proves the pipeline half of the
// unified tuning layer: agent_config reaches agent construction per agent, so a
// knob the harness cannot express fails the run at setup instead of being
// silently dropped into a review nobody can reproduce.
func TestNewPipelineAgent_ThreadsTheAgentProfile(t *testing.T) {
	cfg := &config.Config{
		Agent:       types.AgentAntigravity,
		AgentConfig: map[string]agentcfg.Profile{"antigravity": {Model: "some-model"}},
	}
	_, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err == nil {
		t.Fatal("a model on a harness that cannot express one must fail setup")
	}
	if !strings.Contains(err.Error(), "cannot express model") {
		t.Fatalf("refusal should explain the reason, got: %v", err)
	}
}

func TestNewPipelineAgent_ProfileIsPerAgent(t *testing.T) {
	cfg := &config.Config{
		Agents:      []types.AgentName{types.AgentClaude, types.AgentAntigravity},
		AgentConfig: map[string]agentcfg.Profile{"claude": {Model: "sonnet", Effort: agentcfg.EffortHigh}},
	}
	ag, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err != nil {
		t.Fatalf("a profile set only for claude must not reach antigravity: %v", err)
	}
	_ = ag.Close()
}

// TestNewPipelineAgent_NoProfileIsUnchanged is the backwards-compatibility
// floor at the daemon: a configuration that predates agent_config builds every
// agent exactly as before.
func TestNewPipelineAgent_NoProfileIsUnchanged(t *testing.T) {
	cfg := &config.Config{
		Agent:             types.AgentCodex,
		AgentArgsOverride: map[string][]string{"codex": {"-m", "gpt-5.4"}},
	}
	ag, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err != nil {
		t.Fatalf("newPipelineAgent = %v", err)
	}
	_ = ag.Close()
}

// TestNewPipelineAgent_ReviewAndFixUseDifferentHarnesses exercises the
// production construction and routing path with fake Pi and Codex processes.
// It proves one pipeline can review with Pi, repair with Codex, and retain the
// default harness for every unconfigured purpose.
func TestNewPipelineAgent_ReviewAndFixUseDifferentHarnesses(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell fake is Unix-specific")
	}
	dir := t.TempDir()
	piArgsPath := filepath.Join(dir, "pi-args.log")
	codexArgsPath := filepath.Join(dir, "codex-args.log")
	piPath := filepath.Join(dir, "pi")
	codexPath := filepath.Join(dir, "codex")
	piScript := "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' \"$*\" >> \"" + piArgsPath + "\"\nprintf '%s\\n' '{\"type\":\"agent_end\",\"messages\":[{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"ok\"}]}]}'\n"
	codexScript := "#!/bin/sh\ncat >/dev/null\nprintf '%s\\n' \"$*\" >> \"" + codexArgsPath + "\"\nprintf '%s\\n' '{\"type\":\"item.completed\",\"item\":{\"type\":\"agent_message\",\"text\":\"ok\"}}'\nprintf '%s\\n' '{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}'\n"
	if err := os.WriteFile(piPath, []byte(piScript), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(codexPath, []byte(codexScript), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": piPath, "codex": codexPath},
		AgentConfig: map[string]agentcfg.Profile{
			"pi": {Model: "openrouter/base", Effort: agentcfg.EffortMedium},
		},
		Invocations: map[string]config.AgentInvocation{
			"review":     {Agent: types.AgentPi, Profile: agentcfg.Profile{Model: "openrouter/z-ai/glm-5.3-flash", Effort: agentcfg.EffortHigh}},
			"review-fix": {Agent: types.AgentCodex, Profile: agentcfg.Profile{Model: "gpt-5.6-sol", Effort: agentcfg.EffortMedium}},
		},
	}
	ag, err := newPipelineAgent(context.Background(), cfg, dir, dir, func(bin string) (string, error) { return bin, nil }, runenv.Overlay{})
	if err != nil {
		t.Fatalf("newPipelineAgent: %v", err)
	}
	defer ag.Close()

	wantProviders := map[string]string{"review": "pi", "review-fix": "codex", "lint": "pi"}
	for _, purpose := range []string{"review", "review-fix", "lint"} {
		result, err := ag.Run(context.Background(), agent.RunOpts{Prompt: "work", Purpose: purpose, CWD: dir})
		if err != nil {
			t.Fatalf("Run(%s): %v", purpose, err)
		}
		if result.Provider != wantProviders[purpose] {
			t.Fatalf("Run(%s) provider = %q, want %q", purpose, result.Provider, wantProviders[purpose])
		}
	}
	piRaw, err := os.ReadFile(piArgsPath)
	if err != nil {
		t.Fatal(err)
	}
	piLines := strings.Split(strings.TrimSpace(string(piRaw)), "\n")
	var invocationLines []string
	for _, line := range piLines {
		if strings.Contains(line, "--mode json") {
			invocationLines = append(invocationLines, line)
		}
	}
	if len(invocationLines) != 2 {
		t.Fatalf("Pi invocation argv lines = %q, all lines = %q, want review and lint", invocationLines, piLines)
	}
	for i, want := range []string{
		"--model openrouter/z-ai/glm-5.3-flash --thinking high",
		"--model openrouter/base --thinking medium",
	} {
		if !strings.Contains(invocationLines[i], want) {
			t.Errorf("Pi invocation argv[%d] = %q, want it to contain %q", i, invocationLines[i], want)
		}
	}
	codexRaw, err := os.ReadFile(codexArgsPath)
	if err != nil {
		t.Fatal(err)
	}
	codexArgs := strings.TrimSpace(string(codexRaw))
	for _, want := range []string{"-m gpt-5.6-sol", `-c model_reasoning_effort="medium"`} {
		if !strings.Contains(codexArgs, want) {
			t.Errorf("Codex argv = %q, want it to contain %q", codexArgs, want)
		}
	}
}

func TestNewPipelineAgent_InvocationAgentMustBeRunnable(t *testing.T) {
	cfg := &config.Config{
		Agent: types.AgentCodex,
		Invocations: map[string]config.AgentInvocation{
			"review": {Agent: types.AgentPi},
		},
	}
	_, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), func(bin string) (string, error) {
		if bin == "codex" {
			return "/fake/bin/codex", nil
		}
		return "", os.ErrNotExist
	}, runenv.Overlay{})
	if err == nil || !strings.Contains(err.Error(), `invocations.review agent "pi" is not runnable`) {
		t.Fatalf("newPipelineAgent error = %v, want routed-agent setup refusal", err)
	}
}

func TestNewPipelineAgent_RejectsUnknownPiAgentConfigModelBeforeExecution(t *testing.T) {
	agent.SetPiCatalogEndpointForTest(t, true)
	bin := writePiCatalogStub(t)
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": bin},
		AgentConfig:       map[string]agentcfg.Profile{"pi": {Model: "openrouter/stealth/ox-alpha"}},
	}

	_, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err == nil {
		t.Fatal("unknown Pi model must fail pipeline setup")
	}
	for _, want := range []string{"openrouter/stealth/ox-alpha", "agent_config.pi.model"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("setup error = %q, want %q", err, want)
		}
	}
}

func TestNewPipelineAgent_RejectsUnknownPiArgsOverrideModelWithItsSource(t *testing.T) {
	agent.SetPiCatalogEndpointForTest(t, true)
	bin := writePiCatalogStub(t)
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": bin},
		AgentArgsOverride: map[string][]string{"pi": {"--model", "openrouter/stealth/ox-alpha"}},
	}

	_, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err == nil {
		t.Fatal("unknown Pi override model must fail pipeline setup")
	}
	for _, want := range []string{"openrouter/stealth/ox-alpha", "agent_args_override.pi"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("setup error = %q, want %q", err, want)
		}
	}
}

func TestNewPipelineAgent_AcceptsPiAgentConfigModelPresentInCatalogue(t *testing.T) {
	bin := writePiCatalogStub(t)
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": bin},
		AgentConfig:       map[string]agentcfg.Profile{"pi": {Model: "openrouter/z-ai/glm-5.3"}},
	}

	ag, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{})
	if err != nil {
		t.Fatalf("catalogued Pi model rejected: %v", err)
	}
	_ = ag.Close()
}

// A settings default follows Pi's startup path, which silently falls back on
// anything it cannot use, so an unknown default must warn and continue instead
// of failing setup.
func TestNewPipelineAgent_WarnsOnUnknownPiSettingsDefaultWithoutFailingSetup(t *testing.T) {
	logs := captureDaemonWarnings(t)
	bin := writePiCatalogStub(t)
	agentDir := t.TempDir()
	settingsPath := filepath.Join(agentDir, "settings.json")
	if err := os.WriteFile(settingsPath, []byte(`{"defaultProvider":"openrouter","defaultModel":"stealth/ox-alpha"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": bin},
	}

	ag, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), t.TempDir(), fakeLookPath, runenv.Overlay{
		Set: map[string]string{"PI_CODING_AGENT_DIR": agentDir},
	})
	if err != nil {
		t.Fatalf("an unknown Pi settings default must not fail pipeline setup: %v", err)
	}
	_ = ag.Close()
	for _, want := range []string{"stealth/ox-alpha", settingsPath} {
		if !containsDaemonWarningText(logs, want) {
			t.Fatalf("warnings = %q, want %q", logs.String(), want)
		}
	}
}

// The probe must consult the run worktree, not just the global agent dir: a
// repo can pin its pipeline model in .pi/settings.json. Pi would honor it here
// (defaultProjectTrust always), so the warning must name the project file.
func TestNewPipelineAgent_WarnsOnUnknownPiProjectSettingsDefaultWithoutFailingSetup(t *testing.T) {
	logs := captureDaemonWarnings(t)
	bin := writePiCatalogStub(t)
	workDir := t.TempDir()
	projectSettings := filepath.Join(workDir, ".pi", "settings.json")
	if err := os.MkdirAll(filepath.Dir(projectSettings), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(projectSettings, []byte(`{"defaultProvider":"openrouter","defaultModel":"stealth/ox-alpha"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	agentDir := t.TempDir()
	if err := os.WriteFile(filepath.Join(agentDir, "settings.json"), []byte(`{"defaultProjectTrust":"always"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	cfg := &config.Config{
		Agent:             types.AgentPi,
		AgentPathOverride: map[string]string{"pi": bin},
	}

	ag, err := newPipelineAgent(context.Background(), cfg, t.TempDir(), workDir, fakeLookPath, runenv.Overlay{
		Set: map[string]string{"PI_CODING_AGENT_DIR": agentDir},
	})
	if err != nil {
		t.Fatalf("an unknown Pi project settings default must not fail pipeline setup: %v", err)
	}
	_ = ag.Close()
	for _, want := range []string{"stealth/ox-alpha", projectSettings} {
		if !containsDaemonWarningText(logs, want) {
			t.Fatalf("warnings = %q, want %q", logs.String(), want)
		}
	}
}
