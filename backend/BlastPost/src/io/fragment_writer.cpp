#include "blastpost/io/fragment_writer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include "blastpost/mesh/mesh_ops.hpp"

namespace fs = std::filesystem;

namespace blastpost {
namespace {

std::string xml_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out.push_back(c); break;
    }
  }
  return out;
}

std::string fmt_mass_g(double kg) {
  double g = kg * 1000.0;
  std::ostringstream ss;
  if (g >= 100.0) ss << std::fixed << std::setprecision(1) << g;
  else if (g >= 1.0) ss << std::fixed << std::setprecision(2) << g;
  else if (g >= 0.01) ss << std::fixed << std::setprecision(3) << g;
  else ss << std::scientific << std::setprecision(2) << g;
  return ss.str();
}

std::string fmt_fixed(double v, int prec = 2) {
  std::ostringstream ss;
  ss << std::fixed << std::setprecision(prec) << v;
  return ss.str();
}

RGBColor color_for_fragment(const FragmentInfo& frag,
                            const FragmentResult& res,
                            const FragmentOptions& opts) {
  if (opts.color_by.empty() || opts.color_by == "black") {
    return RGBColor{17, 24, 39};
  }
  float t = 0.0f;
  if (opts.color_by == "velocity") {
    float max_v = 1.0f;
    for (const auto& f : res.fragments) max_v = std::max(max_v, f.speed_m_s);
    t = frag.speed_m_s / max_v;
  } else if (opts.color_by == "plastic_strain") {
    float max_ep = 0.1f;
    for (const auto& f : res.fragments) max_ep = std::max(max_ep, f.mean_plastic_strain);
    t = frag.mean_plastic_strain / max_ep;
  } else if (opts.color_by == "bin") {
    int nb = std::max(1, static_cast<int>(res.bins.size()) - 1);
    t = static_cast<float>(frag.bin_index) / static_cast<float>(nb);
  } else {
    // Default: "mass" (log-compressed for visual contrast across wide mass ranges)
    double m_min = std::max(1e-12, res.min_mass_kg);
    double m_max = std::max(m_min * 1.0001, res.max_mass_kg);
    double denom = std::log10(m_max / m_min);
    if (denom > 1e-12) {
      t = static_cast<float>(std::log10(std::max(m_min, frag.mass_kg) / m_min) / denom);
    }
  }
  t = std::clamp(t, 0.0f, 1.0f);
  return sample_colormap(t, opts.colormap);
}

std::string rgb_hex(RGBColor c) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", c.r, c.g, c.b);
  return std::string(buf);
}

}  // namespace

void write_fragments_csv(const std::string& path, const FragmentResult& result) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Failed to open CSV output: " + path);

  out << "fragment_id,bin_index,object_id,material_id,particle_count,"
      << "mass_kg,mass_g,volume_m3,equiv_diam_mm,"
      << "length_mm,width_mm,thickness_mm,"
      << "vx_m_s,vy_m_s,vz_m_s,speed_m_s,"
      << "mean_plastic_strain,mean_damage,"
      << "centroid_x_m,centroid_y_m,centroid_z_m\n";

  out << std::setprecision(8);
  for (const auto& f : result.fragments) {
    out << f.id << ","
        << f.bin_index << ","
        << f.object_id << ","
        << f.material_id << ","
        << f.particle_count << ","
        << f.mass_kg << ","
        << (f.mass_kg * 1000.0) << ","
        << f.volume_m3 << ","
        << (f.equiv_diameter_m * 1000.0) << ","
        << (f.pca_extents.x * 1000.0f) << ","
        << (f.pca_extents.y * 1000.0f) << ","
        << (f.pca_extents.z * 1000.0f) << ","
        << f.mean_velocity.x << ","
        << f.mean_velocity.y << ","
        << f.mean_velocity.z << ","
        << f.speed_m_s << ","
        << f.mean_plastic_strain << ","
        << f.mean_damage << ","
        << f.centroid.x << ","
        << f.centroid.y << ","
        << f.centroid.z << "\n";
  }
}

void write_fragments_summary_json(const std::string& path, const FragmentResult& result) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Failed to open JSON output: " + path);

  out << std::setprecision(8);
  out << "{\n";
  out << "  \"input_file\": \"" << result.input_file << "\",\n";
  out << "  \"total_input_particles\": " << result.total_input_particles << ",\n";
  out << "  \"target_particles\": " << result.target_particles << ",\n";
  out << "  \"filtered_particles\": " << result.filtered_particles << ",\n";
  out << "  \"failed_particles\": " << result.failed_particles << ",\n";
  out << "  \"fragment_particles\": " << result.fragment_particles << ",\n";
  out << "  \"noise_particles\": " << result.noise_particles << ",\n";
  out << "  \"dp_m\": " << result.dp << ",\n";
  out << "  \"link_radius_m\": " << result.link_radius << ",\n";
  out << "  \"num_fragments\": " << result.fragments.size() << ",\n";
  out << "  \"total_fragment_mass_kg\": " << result.total_fragment_mass_kg << ",\n";
  out << "  \"total_fragment_mass_g\": " << (result.total_fragment_mass_kg * 1000.0) << ",\n";
  out << "  \"failed_mass_kg\": " << result.failed_mass_kg << ",\n";
  out << "  \"noise_mass_kg\": " << result.noise_mass_kg << ",\n";
  out << "  \"unaccounted_mass_kg\": " << result.unaccounted_mass_kg << ",\n";
  out << "  \"unaccounted_mass_g\": " << (result.unaccounted_mass_kg * 1000.0) << ",\n";
  out << "  \"total_target_mass_kg\": " << result.total_target_mass_kg << ",\n";
  out << "  \"total_target_mass_g\": " << (result.total_target_mass_kg * 1000.0) << ",\n";
  out << "  \"min_mass_kg\": " << result.min_mass_kg << ",\n";
  out << "  \"max_mass_kg\": " << result.max_mass_kg << ",\n";
  out << "  \"mean_mass_kg\": " << result.mean_mass_kg << ",\n";
  out << "  \"n50_mass_kg\": " << result.n50_mass_kg << ",\n";
  out << "  \"bins\": [\n";
  for (size_t i = 0; i < result.bins.size(); ++i) {
    const auto& b = result.bins[i];
    out << "    {\n";
    out << "      \"bin_index\": " << b.bin_index << ",\n";
    out << "      \"mass_min_kg\": " << b.mass_min_kg << ",\n";
    out << "      \"mass_max_kg\": " << b.mass_max_kg << ",\n";
    out << "      \"fragment_count\": " << b.fragment_count << ",\n";
    out << "      \"total_mass_kg\": " << b.total_mass_kg << "\n";
    out << "    }" << (i + 1 < result.bins.size() ? "," : "") << "\n";
  }
  out << "  ]\n";
  out << "}\n";
}

void write_fragments_sheet_svg(const std::string& path,
                               const FragmentResult& result,
                               const FragmentOptions& opts) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Failed to open SVG sheet output: " + path);

  // Exact A4 portrait aspect ratio (210:297 = 1:sqrt(2) -> 1400x1980)
  const int svg_w = 1400;
  const int svg_h = 1980;
  const int header_h = 110;
  const int margin_x = 32;
  const int margin_top = 16;
  const int margin_bot = 50;

  float sw = std::max(0.05f, result.sheet_width_m);
  float sh = std::max(0.05f, result.sheet_height_m);

  float draw_w = static_cast<float>(svg_w - 2 * margin_x);
  int draw_h = svg_h - header_h - margin_top - margin_bot;
  float px_per_m = std::min(draw_w / sw, static_cast<float>(draw_h) / sh);
  float offset_x = static_cast<float>(margin_x) + 0.5f * (draw_w - sw * px_per_m);
  float bottom_y = static_cast<float>(header_h + margin_top + draw_h) -
                   0.5f * (static_cast<float>(draw_h) - sh * px_per_m);

  auto to_svg_x = [&](float x_m) -> float {
    return offset_x + x_m * px_per_m;
  };
  auto to_svg_y = [&](float y_m) -> float {
    // y_m = 0 at bottom of sheet, sh at top of sheet
    return bottom_y - y_m * px_per_m;
  };

  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << svg_w
      << "\" height=\"" << svg_h << "\" viewBox=\"0 0 " << svg_w << " " << svg_h << "\">\n";
  out << "<rect width=\"100%\" height=\"100%\" fill=\"#f8fafc\"/>\n";

  // Header Banner
  out << "<rect x=\"0\" y=\"0\" width=\"" << svg_w << "\" height=\"" << header_h
      << "\" fill=\"#0f172a\"/>\n";
  out << "<text x=\"32\" y=\"40\" fill=\"#f8fafc\" font-family=\"sans-serif\" "
      << "font-size=\"22\" font-weight=\"bold\">BlastPost Fragmentation Flat-Sheet Layout</text>\n";

  std::string fname = fs::path(result.input_file).filename().string();
  out << "<text x=\"32\" y=\"68\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"13\">"
      << "Source: " << xml_escape(fname)
      << "  |  Fragments: " << result.fragments.size() << " (" << fmt_mass_g(result.total_fragment_mass_kg) << " g)"
      << "  |  Unaccounted: " << fmt_mass_g(result.unaccounted_mass_kg) << " g"
      << "  |  Total Mass: " << fmt_mass_g(result.total_target_mass_kg) << " g"
      << "  |  N50: " << fmt_mass_g(result.n50_mass_kg) << " g"
      << "</text>\n";
  out << "<text x=\"32\" y=\"92\" fill=\"#64748b\" font-family=\"sans-serif\" font-size=\"12\">"
      << "Continuous portrait layout (largest at top, long axis vertical, max damage "
      << fmt_fixed(opts.max_damage, 2) << ").</text>\n";

  // Continuous sheet background
  out << "<rect x=\"" << margin_x << "\" y=\"" << (header_h + margin_top)
      << "\" width=\"" << fmt_fixed(draw_w, 1) << "\" height=\"" << draw_h
      << "\" fill=\"#ffffff\" stroke=\"#cbd5e1\" stroke-width=\"1.5\"/>\n";

  // Render each fragment as a solid filled silhouette (no dots, no per-fragment labels)
  for (const auto& frag : result.fragments) {
    if (frag.svg_rects.empty()) continue;
    RGBColor col = color_for_fragment(frag, result, opts);
    std::string hex = rgb_hex(col);
    float cx_m = frag.sheet_center.x;
    float cy_m = frag.sheet_center.y;

    out << "<path fill=\"" << hex << "\" stroke=\"" << hex
        << "\" stroke-width=\"0.35\" d=\"";
    for (size_t k = 0; k + 3 < frag.svg_rects.size(); k += 4) {
      float x0 = to_svg_x(cx_m + frag.svg_rects[k + 0]);
      float y1 = to_svg_y(cy_m + frag.svg_rects[k + 1]);  // bottom in SVG (larger y)
      float x1 = to_svg_x(cx_m + frag.svg_rects[k + 2]);
      float y0 = to_svg_y(cy_m + frag.svg_rects[k + 3]);  // top in SVG (smaller y)
      float rw = std::max(0.6f, x1 - x0);
      float rh = std::max(0.6f, y1 - y0);
      if (k > 0) out << ' ';
      out << 'M' << fmt_fixed(x0, 1) << ' ' << fmt_fixed(y0, 1)
          << 'h' << fmt_fixed(rw, 1) << 'v' << fmt_fixed(rh, 1)
          << "h-" << fmt_fixed(rw, 1) << 'Z';
    }
    out << "\"/>\n";
  }

  // Unaccounted-for mass splodge at bottom of sheet (failed + single/small particles)
  if (result.unaccounted_mass_kg > 0.0 && result.unaccounted_width_m > 0.0f) {
    float scx = to_svg_x(result.unaccounted_center_x);
    float scy = to_svg_y(result.unaccounted_center_y);
    float rx = 0.5f * result.unaccounted_width_m * px_per_m;
    float ry = 0.5f * result.unaccounted_height_m * px_per_m;

    // Subtle divider line above unaccounted mass section
    float div_y = scy - ry - 18.0f;
    out << "<line x1=\"" << (margin_x + 24) << "\" y1=\"" << fmt_fixed(div_y, 1)
        << "\" x2=\"" << fmt_fixed(svg_w - margin_x - 24, 1) << "\" y2=\"" << fmt_fixed(div_y, 1)
        << "\" stroke=\"#cbd5e1\" stroke-dasharray=\"6,6\" stroke-width=\"1.2\"/>\n";

    // Organic multi-lobe closed splodge path
    constexpr int N_PTS = 36;
    constexpr double PI = 3.14159265358979323846;
    out << "<path fill=\"#111827\" d=\"";
    for (int k = 0; k < N_PTS; ++k) {
      double th = (2.0 * PI * k) / N_PTS;
      double r_mod = 1.0 + 0.14 * std::sin(3.0 * th + 0.4)
                         + 0.09 * std::cos(5.0 * th - 0.8)
                         + 0.06 * std::sin(7.0 * th + 1.1);
      float px = scx + static_cast<float>(rx * r_mod * std::cos(th));
      float py = scy + static_cast<float>(ry * r_mod * std::sin(th));
      out << (k == 0 ? "M" : " L") << fmt_fixed(px, 1) << " " << fmt_fixed(py, 1);
    }
    out << " Z\"/>\n";

    double pct = (result.total_target_mass_kg > 0.0)
                     ? (100.0 * result.unaccounted_mass_kg / result.total_target_mass_kg)
                     : 0.0;
    out << "<text x=\"" << fmt_fixed(scx, 1) << "\" y=\"" << fmt_fixed(scy + ry + 22.0f, 1)
        << "\" text-anchor=\"middle\" fill=\"#0f172a\" font-family=\"monospace\" "
        << "font-size=\"12\" font-weight=\"bold\">Unaccounted Mass (Failed + Single/Small Particles): "
        << fmt_mass_g(result.unaccounted_mass_kg) << " g (" << fmt_fixed(pct, 1)
        << "%)  |  " << (result.failed_particles + result.noise_particles) << " particles</text>\n";
  }

  // Physical Scale Bar at bottom-left
  double target_bar_m = 0.05;  // 50 mm default
  if (sw < 0.25f) target_bar_m = 0.02;
  else if (sw > 1.5f) target_bar_m = 0.10;
  float bar_px = static_cast<float>(target_bar_m) * px_per_m;
  int bar_y = svg_h - 24;
  out << "<line x1=\"" << margin_x << "\" y1=\"" << bar_y
      << "\" x2=\"" << fmt_fixed(margin_x + bar_px, 1) << "\" y2=\"" << bar_y
      << "\" stroke=\"#0f172a\" stroke-width=\"3\"/>\n";
  out << "<text x=\"" << fmt_fixed(margin_x + bar_px + 10.0f, 1) << "\" y=\"" << (bar_y + 4)
      << "\" fill=\"#0f172a\" font-family=\"monospace\" font-size=\"13\">"
      << fmt_fixed(target_bar_m * 1000.0, 0) << " mm scale</text>\n";

  out << "</svg>\n";
}

void write_fragments_distribution_svg(const std::string& path,
                                      const FragmentResult& result) {
  std::ofstream out(path);
  if (!out) throw std::runtime_error("Failed to open SVG distribution output: " + path);

  const int W = 1280;
  const int H = 560;
  out << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << W
      << "\" height=\"" << H << "\" viewBox=\"0 0 " << W << " " << H << "\">\n";
  out << "<rect width=\"100%\" height=\"100%\" fill=\"#ffffff\"/>\n";
  out << "<text x=\"40\" y=\"38\" fill=\"#0f172a\" font-family=\"sans-serif\" "
      << "font-size=\"20\" font-weight=\"bold\">Fragment Mass &amp; Size Distribution</text>\n";
  out << "<text x=\"40\" y=\"60\" fill=\"#475569\" font-family=\"monospace\" font-size=\"13\">"
      << "Fragments: " << result.fragments.size()
      << "  |  Total Mass: " << fmt_mass_g(result.total_fragment_mass_kg) << " g"
      << "  |  Mean: " << fmt_mass_g(result.mean_mass_kg) << " g"
      << "  |  N50: " << fmt_mass_g(result.n50_mass_kg) << " g"
      << "</text>\n";

  // Left Panel: Bin Histogram (Fragment Count & Bin Mass)
  const int lx0 = 80, ly0 = 95, lw = 520, lh = 370;
  out << "<rect x=\"" << lx0 << "\" y=\"" << ly0 << "\" width=\"" << lw << "\" height=\"" << lh
      << "\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";
  out << "<text x=\"" << (lx0 + lw / 2) << "\" y=\"" << (ly0 - 10)
      << "\" text-anchor=\"middle\" fill=\"#1e293b\" font-family=\"sans-serif\" "
      << "font-size=\"14\" font-weight=\"bold\">Fragment Count per Mass Bin</text>\n";

  size_t max_cnt = 1;
  for (const auto& b : result.bins) max_cnt = std::max(max_cnt, b.fragment_count);
  size_t nb = std::max<size_t>(1, result.bins.size());
  float slot_w = static_cast<float>(lw) / static_cast<float>(nb);
  float bar_w = slot_w * 0.65f;

  for (size_t i = 0; i < result.bins.size(); ++i) {
    const auto& b = result.bins[i];
    float frac = static_cast<float>(b.fragment_count) / static_cast<float>(max_cnt);
    float bh = frac * static_cast<float>(lh - 30);
    float bx = static_cast<float>(lx0) + (static_cast<float>(i) + 0.5f) * slot_w - 0.5f * bar_w;
    float by = static_cast<float>(ly0 + lh) - bh;

    out << "<rect x=\"" << fmt_fixed(bx, 1) << "\" y=\"" << fmt_fixed(by, 1)
        << "\" width=\"" << fmt_fixed(bar_w, 1) << "\" height=\"" << fmt_fixed(bh, 1)
        << "\" fill=\"#2563eb\" rx=\"3\"/>\n";
    out << "<text x=\"" << fmt_fixed(bx + 0.5f * bar_w, 1) << "\" y=\"" << fmt_fixed(by - 6.0f, 1)
        << "\" text-anchor=\"middle\" fill=\"#0f172a\" font-family=\"monospace\" font-size=\"12\">"
        << b.fragment_count << "</text>\n";

    // X-axis bin range label
    out << "<text x=\"" << fmt_fixed(bx + 0.5f * bar_w, 1) << "\" y=\"" << (ly0 + lh + 18)
        << "\" text-anchor=\"middle\" fill=\"#475569\" font-family=\"monospace\" font-size=\"11\">"
        << fmt_mass_g(b.mass_min_kg) << "-" << fmt_mass_g(b.mass_max_kg) << "g</text>\n";
  }

  // Right Panel: Cumulative Mass Fraction vs Fragment Mass
  const int rx0 = 680, ry0 = 95, rw = 540, rh = 370;
  out << "<rect x=\"" << rx0 << "\" y=\"" << ry0 << "\" width=\"" << rw << "\" height=\"" << rh
      << "\" fill=\"#f8fafc\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\n";
  out << "<text x=\"" << (rx0 + rw / 2) << "\" y=\"" << (ry0 - 10)
      << "\" text-anchor=\"middle\" fill=\"#1e293b\" font-family=\"sans-serif\" "
      << "font-size=\"14\" font-weight=\"bold\">Cumulative Mass Distribution</text>\n";

  if (!result.fragments.empty() && result.total_fragment_mass_kg > 0.0) {
    std::vector<double> masses;
    masses.reserve(result.fragments.size());
    for (const auto& f : result.fragments) masses.push_back(f.mass_kg);
    std::sort(masses.begin(), masses.end());

    double m_min = masses.front();
    double m_max = std::max(m_min * 1.0001, masses.back());

    std::ostringstream poly;
    double cum = 0.0;
    for (size_t i = 0; i < masses.size(); ++i) {
      cum += masses[i];
      double frac_x = (masses[i] - m_min) / (m_max - m_min);
      double frac_y = cum / result.total_fragment_mass_kg;
      float px = static_cast<float>(rx0) + static_cast<float>(frac_x) * static_cast<float>(rw);
      float py = static_cast<float>(ry0 + rh) - static_cast<float>(frac_y) * static_cast<float>(rh);
      if (i > 0) poly << " ";
      poly << fmt_fixed(px, 1) << "," << fmt_fixed(py, 1);
    }

    out << "<polyline fill=\"none\" stroke=\"#dc2626\" stroke-width=\"2.5\" points=\""
        << poly.str() << "\"/>\n";

    // N50 horizontal dashed line
    float y_50 = static_cast<float>(ry0 + rh) - 0.5f * static_cast<float>(rh);
    out << "<line x1=\"" << rx0 << "\" y1=\"" << fmt_fixed(y_50, 1)
        << "\" x2=\"" << (rx0 + rw) << "\" y2=\"" << fmt_fixed(y_50, 1)
        << "\" stroke=\"#64748b\" stroke-dasharray=\"5,5\" stroke-width=\"1.2\"/>\n";
    out << "<text x=\"" << (rx0 + 8) << "\" y=\"" << fmt_fixed(y_50 - 6.0f, 1)
        << "\" fill=\"#475569\" font-family=\"monospace\" font-size=\"11\">50% Mass (N50 = "
        << fmt_mass_g(result.n50_mass_kg) << " g)</text>\n";

    out << "<text x=\"" << rx0 << "\" y=\"" << (ry0 + rh + 18)
        << "\" fill=\"#475569\" font-family=\"monospace\" font-size=\"11\">"
        << fmt_mass_g(m_min) << " g</text>\n";
    out << "<text x=\"" << (rx0 + rw) << "\" y=\"" << (ry0 + rh + 18)
        << "\" text-anchor=\"end\" fill=\"#475569\" font-family=\"monospace\" font-size=\"11\">"
        << fmt_mass_g(m_max) << " g</text>\n";
  }

  out << "</svg>\n";
}

void write_point_cloud_vtp(const std::string& path,
                           const PointCloud& cloud,
                           const std::vector<RGBColor>& colors,
                           bool ascii) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("Failed to open VTP output: " + path);

  const size_t n = cloud.points.size();
  out << "<?xml version=\"1.0\"?>\n";
  out << "<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n";
  out << "  <PolyData>\n";
  out << "    <Piece NumberOfPoints=\"" << n << "\" NumberOfVerts=\"" << n
      << "\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">\n";

  out << "      <PointData>\n";
  if (colors.size() == n) {
    out << "        <DataArray type=\"UInt8\" Name=\"Col\" NumberOfComponents=\"3\" format=\"ascii\">\n";
    for (size_t i = 0; i < n; ++i) {
      out << static_cast<int>(colors[i].r) << " "
          << static_cast<int>(colors[i].g) << " "
          << static_cast<int>(colors[i].b) << "\n";
    }
    out << "        </DataArray>\n";
  }
  for (const auto& fa : cloud.fields) {
    out << "        <DataArray type=\"Float32\" Name=\"" << xml_escape(fa.name)
        << "\" NumberOfComponents=\"" << fa.num_components << "\" format=\"ascii\">\n";
    for (size_t i = 0; i < fa.values.size(); ++i) {
      out << fa.values[i] << ((i + 1) % 8 == 0 ? "\n" : " ");
    }
    out << "\n        </DataArray>\n";
  }
  out << "      </PointData>\n";

  out << "      <Points>\n";
  out << "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n";
  (void)ascii;
  for (size_t i = 0; i < n; ++i) {
    out << cloud.points[i].x << " " << cloud.points[i].y << " " << cloud.points[i].z << "\n";
  }
  out << "        </DataArray>\n";
  out << "      </Points>\n";

  out << "      <Verts>\n";
  out << "        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n";
  for (size_t i = 0; i < n; ++i) out << i << ((i + 1) % 16 == 0 ? "\n" : " ");
  out << "\n        </DataArray>\n";
  out << "        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n";
  for (size_t i = 0; i < n; ++i) out << (i + 1) << ((i + 1) % 16 == 0 ? "\n" : " ");
  out << "\n        </DataArray>\n";
  out << "      </Verts>\n";

  out << "    </Piece>\n";
  out << "  </PolyData>\n";
  out << "</VTKFile>\n";
}

}  // namespace blastpost
