class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "0.4.0"
  license any_of: ["MIT", "Apache-2.0"]

  depends_on "z3" => :recommended

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "972c59aa326d56cb57d4afe0aa53307e6929131ab173b5d88e668d8145aed4e7"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "06f06e9faebdfb6b10a147bf476800942a01d7c1f694d7386337eef3e2e56472"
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
