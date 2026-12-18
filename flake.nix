{
  description = "Pinned Gufo source-extension package for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)";
  inputs.gufo.url = "github:gufo-org/gufo/v0.43.0";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
    lib.x86_64-linux.mkServe = args: gufo.lib.mkGufoServe (args // {
      system = "x86_64-linux";
      gufo = self.packages.x86_64-linux.default;
    });
  };
}
