#include "engine/preset/preset_library.h"

#include <algorithm>
#include <cctype>
#include <set>

namespace md::preset {

namespace {

std::string ToLower(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

bool HasExtensionCaseInsensitive(const std::filesystem::path& p, std::string_view ext) {
    return ToLower(p.extension().string()) == ext;
}

}  // namespace

size_t PresetLibrary::ScanDirectory(const std::filesystem::path& root_dir) {
    entries_.clear();
    categories_.clear();
    texture_dirs_.clear();
    active_root_.clear();

    std::error_code ec;
    if (root_dir.empty() || !std::filesystem::exists(root_dir, ec)) {
        return 0;
    }

    active_root_ = std::filesystem::weakly_canonical(root_dir, ec);
    if (ec) active_root_ = root_dir;

    // Collect candidate texture directories (prefer dedicated Textures/ dir so preset preview thumbnails aren't indexed)
    for (const char* sub : {"Textures", "textures", "data/textures"}) {
        auto td = active_root_ / sub;
        if (std::filesystem::is_directory(td, ec)) {
            texture_dirs_.push_back(td);
        }
    }
    if (texture_dirs_.empty()) {
        texture_dirs_.push_back(active_root_);
    }

    // If root contains a "Presets" subdirectory (e.g. Cream of the Crop layout), use it as category base
    std::filesystem::path preset_base = active_root_;
    if (std::filesystem::is_directory(active_root_ / "Presets", ec)) {
        preset_base = active_root_ / "Presets";
    }

    std::set<std::string> cat_set;
    for (auto it = std::filesystem::recursive_directory_iterator(
             active_root_, std::filesystem::directory_options::skip_permission_denied, ec);
         it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) continue;
        if (!it->is_regular_file(ec)) continue;
        const auto& path = it->path();
        if (!HasExtensionCaseInsensitive(path, ".milk")) continue;

        PresetEntry entry;
        entry.full_path = path;
        entry.name = path.stem().string();

        auto rel = std::filesystem::relative(path, preset_base, ec);
        if (ec || rel.empty()) rel = path.filename();
        entry.display_path = rel.generic_string();

        auto parent = rel.parent_path();
        if (parent.empty() || parent == ".") {
            entry.category = "Root";
        } else {
            entry.category = parent.begin()->string();
        }
        cat_set.insert(entry.category);
        entries_.push_back(std::move(entry));
    }

    std::sort(entries_.begin(), entries_.end(), [](const PresetEntry& a, const PresetEntry& b) {
        return a.display_path < b.display_path;
    });

    categories_.push_back("All");
    for (const auto& c : cat_set) {
        categories_.push_back(c);
    }

    return entries_.size();
}

size_t PresetLibrary::AutoDiscover(const std::filesystem::path& exe_dir, const std::filesystem::path& explicit_dir) {
    std::vector<std::filesystem::path> candidates;
    if (!explicit_dir.empty()) candidates.push_back(explicit_dir);
    if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / "presets");
        candidates.push_back(exe_dir / "assets" / "presets");
        // Also walk up from build/<preset>/ to repo root!
        const auto repo_guess = exe_dir.parent_path().parent_path();
        if (!repo_guess.empty()) {
            candidates.push_back(repo_guess / "user_presets");
            candidates.push_back(repo_guess / "assets" / "presets");
        }
    }
    candidates.push_back(std::filesystem::current_path() / "user_presets");
    candidates.push_back(std::filesystem::current_path() / "presets");
    candidates.push_back(std::filesystem::current_path() / "assets" / "presets");

    for (const auto& dir : candidates) {
        if (ScanDirectory(dir) > 0) {
            // Also register repo/assets/presets textures if available as fallback
            return entries_.size();
        }
    }
    return 0;
}

std::vector<size_t> PresetLibrary::Filter(const std::string& category, const std::string& search_query) const {
    const bool all_cats = category.empty() || category == "All";
    const std::string q_lower = ToLower(search_query);

    std::vector<size_t> result;
    result.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (!all_cats && e.category != category) continue;
        if (!q_lower.empty()) {
            if (ToLower(e.display_path).find(q_lower) == std::string::npos) continue;
        }
        result.push_back(i);
    }
    return result;
}

}  // namespace md::preset
