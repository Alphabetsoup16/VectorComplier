# frozen_string_literal: true

# Homebrew formula for the VectorCompiler `manifold` MCP/CLI and `vectorc` binaries.
class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "1.7.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "z3" => :recommended

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "3dd760749ac3329e274a60f4b8c2f0d5aafc82440fed3de22d26ef679b56522e"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "9e0e4be5d8c7711aa5c644db778e00ca9ae20664a9ce7cb3134ea5452b3ffc8a"
    end
  end

  def install
    bin.install "manifold"
    bin.install "vectorc" if File.exist?("vectorc")
  end

  test do
    tools = shell_output("#{bin}/manifold tools --json")
    assert_match "manifold_synth", tools
    assert_match "manifold_superopt", tools
  end
end
