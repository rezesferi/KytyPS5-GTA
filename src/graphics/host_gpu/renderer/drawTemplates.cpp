#include "graphics/host_gpu/renderer/drawTemplates.h"

#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/shader.h"

#include <cstdlib>
#include <xxhash.h>

namespace Libs::Graphics {

uint64_t DrawResourceKey(std::span<const ShaderStageRuntime* const> stages) {
	if (stages.empty()) {
		return 0;
	}
	// The words go through one buffer: a few hundred bytes a draw, hashed at once.
	thread_local std::vector<uint32_t> words;
	words.clear();
	const auto add_pointer = [&](const void* pointer) {
		const auto value = reinterpret_cast<uint64_t>(pointer);
		words.push_back(static_cast<uint32_t>(value));
		words.push_back(static_cast<uint32_t>(value >> 32u));
	};
	const auto add_values = [&](const std::vector<ShaderRecompiler::IR::DescriptorValue>& values) {
		words.push_back(static_cast<uint32_t>(values.size()));
		for (const auto& value: values) {
			words.push_back(value.dword_count);
			words.insert(words.end(), value.dwords.begin(), value.dwords.begin() + value.dword_count);
		}
	};
	for (const auto* stage: stages) {
		add_pointer(stage->module);
		const auto& snapshot = *stage->resources;
		add_values(snapshot.images);
		add_values(snapshot.samplers);
		words.push_back(static_cast<uint32_t>(snapshot.image_tables.size()));
		for (const auto& table: snapshot.image_tables) {
			words.push_back(static_cast<uint32_t>(table.slots_id));
			words.push_back(static_cast<uint32_t>(table.slots_id >> 32u));
		}
	}
	const auto key = XXH3_64bits(words.data(), words.size() * sizeof(uint32_t));
	return key != 0 ? key : 1;
}

bool DrawTemplatesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DRAW_TEMPLATES");
		return value != nullptr && value[0] != 0 && value[0] != '0';
	}();
	return enabled;
}

} // namespace Libs::Graphics
