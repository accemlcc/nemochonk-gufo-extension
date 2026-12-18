#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::nemochonk {

bool ProbeNemoChonkGguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "nemochonk") {
    return false;
  }
  const auto type = reader.GetMetadataString("general.type").value_or("model");
  return type == "model";
}

bool ProbeNemoChonk(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    core::GgufOpenOptions opts{};
    opts.allow_unsized_tensors = true;
    const auto reader =
        core::GgufReader::OpenFile(path.string(), &error, opts);
    return reader != nullptr && ProbeNemoChonkGguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::nemochonk
