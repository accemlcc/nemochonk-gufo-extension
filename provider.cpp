#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

void nemochonk_provider_register(gufo::ext::Registry& registry) {
  namespace nc = gufo::models::nemochonk;
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &nc::ProbeNemoChonk,
      .probe_gguf = &nc::ProbeNemoChonkGguf,
      .create = &nc::CreateNemoChonkTextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &nc::ProbeSamplingDefaults,
      .accepts_unsized_tensors = true,
  });
}
