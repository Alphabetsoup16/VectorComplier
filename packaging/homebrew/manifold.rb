# frozen_string_literal: true

# Homebrew formula for the VectorCompiler `manifold` MCP/CLI and `vectorc` binaries.
class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "6.12.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "z3" => :recommended

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "b7047026f8c14a395df785106933627718e92e9b46634640195508c2d3bc604e"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "d5825835cc1dd4cdd1408938e03e2c7f37cd03738620164157033506632eb6fc"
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
