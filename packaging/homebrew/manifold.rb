class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 verifier MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "0.3.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "046932253aacb4075b95ce9981700efa27afd7c78c4d26908c94591f40b6a374"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "e3205fbd5467daee07a252e4eecc940ecca8c5f32a2634e97c586bd6d9308440"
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
