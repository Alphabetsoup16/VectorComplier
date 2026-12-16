class Manifold < Formula
  desc "Latent-first Wasm neural compiler, egg e-graph optimizer, and Z3 verifier MCP/CLI"
  homepage "https://github.com/Alphabetsoup16/VectorComplier"
  version "0.2.0"
  license any_of: ["MIT", "Apache-2.0"]

  on_macos do
    on_arm do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-aarch64-apple-darwin.tar.gz"
      sha256 "29f36743c3b6356ed48bfba731663112bdf26aaf9f90a1e01d0e5af8df51cd65"
    end
  end

  on_linux do
    on_intel do
      url "https://github.com/Alphabetsoup16/VectorComplier/releases/download/v#{version}/manifold-v#{version}-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "3d896ab241ae6a1e9e4a5ad11591848b464890862fb04407998d93ae4d1fead5"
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
