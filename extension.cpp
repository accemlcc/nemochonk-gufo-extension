#include <gufo/ext/generated/nemochonk_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

void nemochonk_register(gufo::ext::Registry& registry) {
  gufo::ext::RegisterToolDialect(gufo::models::nemochonk::ToolDialect());
#if !defined(ENGINE_ENABLE_HIP)
  namespace nc = gufo::models::nemochonk;
  registry.AddProvider(
      gufo::ext::generated::extension_nemochonk::kProvider_nemochonk);
  registry.AddTextProvider({
      .id = "nemochonk",
      .probe = &nc::ProbeNemoChonk,
      .probe_gguf = &nc::ProbeNemoChonkGguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &nc::ProbeSamplingDefaults,
      .accepts_unsized_tensors = true,
  });
#else
  (void)registry;
#endif
}
