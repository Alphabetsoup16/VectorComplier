class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 verifier MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "0.1.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "5aae90269449b5a005327599b7a68bd55291e5723e45cf5bd944b8c73c12996b"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "69d12c8fc4ba22289d7019d89b10fab47de43af4aac7697ffd9c25b086284859"
    end
  end

  depends_on "z3" => :recommended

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
