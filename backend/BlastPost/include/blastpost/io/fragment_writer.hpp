#pragma once

#include <string>
#include "blastpost/pipeline/fragment_pipeline.hpp"

namespace blastpost {

void write_fragments_csv(const std::string& path, const FragmentResult& result);

void write_fragments_summary_json(const std::string& path, const FragmentResult& result);

void write_fragments_sheet_svg(const std::string& path,
                               const FragmentResult& result,
                               const FragmentOptions& opts);

void write_fragments_distribution_svg(const std::string& path,
                                      const FragmentResult& result);

void write_point_cloud_vtp(const std::string& path,
                           const PointCloud& cloud,
                           const std::vector<RGBColor>& colors,
                           bool ascii = false);

}  // namespace blastpost
