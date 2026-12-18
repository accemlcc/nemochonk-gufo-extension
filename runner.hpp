#pragma once

#include <gufo/ext/text.hpp>

#include <memory>
#include <string>

namespace gufo::models::nemochonk {

[[nodiscard]] std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::nemochonk
