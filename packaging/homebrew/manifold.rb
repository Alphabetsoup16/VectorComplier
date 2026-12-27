# frozen_string_literal: true

# Homebrew formula for the VectorCompiler `manifold` MCP/CLI and `vectorc` binaries.
class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "6.11.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "z3" => :recommended

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "0feeb97ae41292aec2ae489bb9b562249c4c5860dfb7477b54dc3cba445f2bcd"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "f8953343cdf157bd519f4336557804b990dabd92aad82384836c827793892cf5"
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
    assert_match "manifold_synth", tools
    assert_match "manifold_superopt", tools
  end
end
