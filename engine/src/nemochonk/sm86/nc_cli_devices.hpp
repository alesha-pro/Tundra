// SPDX-License-Identifier: MIT
// Pure host CLI device-selector and placement validator shared by Nano SM86 main and host tests.
#pragma once

#include <algorithm>
#include <charconv>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

inline bool nc_parse_strict_int(std::string_view s, int& out) {
    if (s.empty()) return false;
    int val = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), val);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size()) return false;
    out = val;
    return true;
}

inline bool nc_parse_gpu_ids_strict(std::string_view csv, std::vector<int>& out, std::string& err) {
    out.clear();
    if (csv.empty()) {
        err = "--gpu-ids expects a non-empty comma-separated list of GPU IDs";
        return false;
    }
    std::size_t pos = 0;
    while (true) {
        const std::size_t comma = csv.find(',', pos);
        const std::string_view part = (comma == std::string_view::npos)
            ? csv.substr(pos)
            : csv.substr(pos, comma - pos);
        int id = 0;
        if (!nc_parse_strict_int(part, id) || id < 0) {
            err = "--gpu-ids expects non-negative integer device IDs, got '" + std::string(csv) + "'";
            out.clear();
            return false;
        }
        if (std::find(out.begin(), out.end(), id) != out.end()) {
            err = "--gpu-ids contains duplicate device ID " + std::to_string(id);
            out.clear();
            return false;
        }
        out.push_back(id);
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    if (out.empty()) {
        err = "--gpu-ids expects a non-empty comma-separated list of GPU IDs";
        return false;
    }
    return true;
}

inline bool nc_is_valid_placement_name(std::string_view place) {
    return place == "auto" || place == "split" ||
           place == "tp" || place == "tp2" || place == "tp3" || place == "tp4";
}

inline int nc_placement_tp_degree(std::string_view place) {
    if (place == "tp2") return 2;
    if (place == "tp3") return 3;
    if (place == "tp4") return 4;
    return 0;
}

inline bool nc_resolve_cli_devices(
    int tp_size,
    const std::string& placement,
    const std::string& weights_mode,
    int num_gpus_flag,
    bool gpu_ids_explicit,
    std::vector<int>& gpu_ids,
    std::string& err)
{
    if (weights_mode != "original" && weights_mode != "fast") {
        err = "--weights must be original or fast";
        return false;
    }
    if (tp_size < 0 || tp_size > 4) {
        err = "--tp must be 1, 2, 3, or 4";
        return false;
    }
    if (!nc_is_valid_placement_name(placement)) {
        err = "unknown --placement: " + placement;
        return false;
    }
    const int place_tp = nc_placement_tp_degree(placement);
    const bool explicit_tp_place = (placement == "tp" || place_tp >= 2);
    if (tp_size == 1 && explicit_tp_place) {
        err = "--tp 1 conflicts with TP --placement";
        return false;
    }
    if (tp_size >= 2 && placement == "split") {
        err = "--tp conflicts with --placement split";
        return false;
    }
    if (tp_size >= 2 && place_tp >= 2 && tp_size != place_tp) {
        err = "--tp conflicts with --placement";
        return false;
    }
    if (num_gpus_flag == 0 || num_gpus_flag < -1 || num_gpus_flag > 8) {
        err = "--gpus must be an integer between 1 and 8";
        return false;
    }
    const int eff_tp = (tp_size >= 2) ? tp_size : place_tp;

    if (gpu_ids_explicit) {
        if (gpu_ids.empty()) {
            err = "--gpu-ids expects at least one device ID";
            return false;
        }
        if (num_gpus_flag > 0 && static_cast<int>(gpu_ids.size()) != num_gpus_flag) {
            err = "--gpus " + std::to_string(num_gpus_flag) +
                  " disagrees with --gpu-ids count (" + std::to_string(gpu_ids.size()) + ")";
            return false;
        }
        // Preserve explicit ordered device IDs when --gpus matches or is omitted.
    } else if (num_gpus_flag > 0) {
        gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) gpu_ids.push_back(g);
    } else if (eff_tp >= 2) {
        gpu_ids.clear();
        for (int g = 0; g < eff_tp; ++g) gpu_ids.push_back(g);
    }

    if (eff_tp >= 2 && static_cast<int>(gpu_ids.size()) != eff_tp) {
        err = "--tp " + std::to_string(eff_tp) +
              " disagrees with selected GPU count (" + std::to_string(gpu_ids.size()) + ")";
        return false;
    }
    return true;
}

}  // namespace strata::nemochonk
