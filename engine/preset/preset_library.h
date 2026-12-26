#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace md::preset {

struct PresetEntry {
    std::string name;               // Filename without .milk
    std::string category;           // Top-level subfolder name (e.g. "Fractal", "Dancer", "Root")
    std::string display_path;       // Relative path for search & UI display
    std::filesystem::path full_path;
};

// Recursively discovers .milk presets and associated Textures/ directories across user & bundled paths.
class PresetLibrary {
public:
    // Scans a root folder (supports both direct *.milk and Cream-of-the-Crop Presets/ + Textures/ layouts).
    size_t ScanDirectory(const std::filesystem::path& root_dir);

    // Auto-discovers preset folders in priority order: explicit_dir -> exe_dir/presets -> user_presets -> assets/presets.
    size_t AutoDiscover(const std::filesystem::path& exe_dir, const std::filesystem::path& explicit_dir = {});

    const std::vector<PresetEntry>& Entries() const { return entries_; }
    const std::vector<std::string>& Categories() const { return categories_; }
    const std::vector<std::filesystem::path>& TextureSearchDirs() const { return texture_dirs_; }
    const std::filesystem::path& ActiveRoot() const { return active_root_; }

    // Builds filtered index list matching optional category and case-insensitive substring query.
    std::vector<size_t> Filter(const std::string& category, const std::string& search_query) const;

private:
    std::filesystem::path active_root_;
    std::vector<PresetEntry> entries_;
    std::vector<std::string> categories_;
    std::vector<std::filesystem::path> texture_dirs_;
};

}  // namespace md::preset
