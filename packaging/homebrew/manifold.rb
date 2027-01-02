# frozen_string_literal: true

# Homebrew formula for the VectorCompiler `manifold` MCP/CLI and `vectorc` binaries.
class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "6.18.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "z3" => :recommended

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "1660c4ba4a25c08e239748818c89abe91679701cd5f3061cb10b70974b5f2fed"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "d39474385bfd2c3a9c707c7fa1bcc3ba2cd3dd6827d0ff5060ff3dc41002f518"
    end
  end

  def install
    bin.install "manifold"
    bin.install "vectorc" if File.exist?("vectorc")
  end

  test do
    tools = shell_output("#{bin}/manifold tools --json")
    assert_equal "5", shell_output("#{bin}/manifold solve 'x y xor popcnt' --input '[215,107]'").strip
    assert_match "manifold_solve", shell_output("#{bin}/manifold tools --compact --brief")
    assert_equal "[20]", pipe_output("#{bin}/manifold solve '(x+y)*z' --input -", "[[2,3,4]]", 0).strip
    assert_match "manifold_solve", shell_output("#{bin}/manifold tools --compact --attached --brief")
    assert_match "manifold_synth", tools
    assert_match "manifold_superopt", tools
  end
end
