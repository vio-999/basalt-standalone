#include "bw/pose_viz.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#ifdef BW_HAVE_HIGHGUI
#include <opencv2/highgui.hpp>
#endif
#ifdef BW_HAVE_VIDEOIO
#include <opencv2/videoio.hpp>
#endif

#include "bw/config.h"

namespace bw {

// ---------------------------------------------------------------------------------
// Config file
// ---------------------------------------------------------------------------------
#define VIZ_READ_D(name) \
  if (kv.count(#name)) name = std::stod(kv[#name].at(0));
#define VIZ_READ_I(name) \
  if (kv.count(#name)) name = std::stoi(kv[#name].at(0));
#define VIZ_READ_B(name) \
  if (kv.count(#name)) name = (kv[#name].at(0) == "true" || kv[#name].at(0) == "1");

bool VizConfig::load(const std::string& path) {
  auto kv = readKeyValueFile(path);
  if (kv.empty()) return false;
  VIZ_READ_D(world_axis_length);
  VIZ_READ_I(world_axis_width);
  VIZ_READ_D(imu_axis_length);
  VIZ_READ_I(imu_axis_width);
  VIZ_READ_D(cam_axis_length);
  VIZ_READ_I(cam_axis_width);
  VIZ_READ_D(preint_axis_length);
  VIZ_READ_I(preint_axis_width);
  VIZ_READ_D(preint_sample_axis_length);
  VIZ_READ_I(preint_sample_axis_width);
  VIZ_READ_I(preint_sample_every);
  VIZ_READ_D(history_axis_length);
  VIZ_READ_I(history_axis_width);
  VIZ_READ_I(history_every);
  VIZ_READ_B(history_show_cameras);
  VIZ_READ_B(show_cam_frustum);
  VIZ_READ_D(cam_frustum_depth);
  VIZ_READ_I(trajectory_width);
  VIZ_READ_B(show_cam_trajectory);
  VIZ_READ_I(preint_history);
  VIZ_READ_I(preint_path_width);
  VIZ_READ_B(show_grid);
  VIZ_READ_D(grid_half_size);
  VIZ_READ_D(grid_step);
  VIZ_READ_B(show_labels);
  VIZ_READ_B(show_legend);
  VIZ_READ_I(window_width);
  VIZ_READ_I(window_height);
  VIZ_READ_D(view_fov_deg);
  VIZ_READ_D(view_azimuth_deg);
  VIZ_READ_D(view_elevation_deg);
  VIZ_READ_D(view_distance);
  VIZ_READ_B(view_follow);
  VIZ_READ_D(view_move_step);
  VIZ_READ_B(show_window);
  VIZ_READ_I(wait_ms);
  VIZ_READ_I(draw_every);
  VIZ_READ_B(save_video);
  VIZ_READ_D(video_fps);
  VIZ_READ_B(save_final_image);
  return true;
}

namespace {

// BGR colors. Axis convention: X red, Y green, Z blue.
const cv::Scalar kAxisX(0, 0, 255);
const cv::Scalar kAxisY(0, 220, 0);
const cv::Scalar kAxisZ(255, 110, 0);
const cv::Scalar kBackground(28, 28, 28);
const cv::Scalar kGrid(55, 55, 55);
const cv::Scalar kGridMajor(85, 85, 85);
const cv::Scalar kImuTraj(235, 235, 235);
const cv::Scalar kCamColor[2] = {cv::Scalar(255, 230, 0), cv::Scalar(255, 0, 230)};  // cyan, magenta
const cv::Scalar kPreint(0, 165, 255);  // orange
const cv::Scalar kKeyframe(0, 230, 255);  // yellow
const cv::Scalar kText(230, 230, 230);
const char* kWindowName = "bw_vio pose viewer";

// 3D primitives collected before projection
struct Seg {
  Vec3 a, b;
  cv::Scalar color;
  int width;
};
struct Dot {
  Vec3 p;
  cv::Scalar color;
  int radius;
};
struct Label {
  Vec3 p;
  std::string text;
  cv::Scalar color;
};

}  // namespace

// ---------------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------------
struct PoseVisualizer::Impl {
  VizConfig cfg;
  std::string out_dir;

  // normalized frustum extents per camera: x_left, x_right, y_top, y_bottom (at depth 1)
  std::vector<cv::Vec4d> frusta;

  // history
  std::vector<Vec3> traj_imu;
  std::vector<bool> traj_break;  // true: no line from the previous pose to this one
  std::vector<std::vector<Vec3>> traj_cam;
  std::vector<Vec3> keyframes;
  std::vector<SE3> hist_imu;
  std::vector<std::vector<SE3>> hist_cam;
  std::deque<std::vector<SE3>> preint_paths;  // last intervals, each ends at the predicted pose
  VizFrame last;
  bool have_last = false;
  int64_t t_first_ns = 0;
  size_t frame_count = 0;

  // view state
  double az = 0, el = 0, dist = 1;
  bool follow = true;
  Vec3 target = Vec3::Zero();

  // window / video state
  bool window_open = false;
  bool closed_by_user = false;
  bool paused = false;
  bool dragging = false;
  cv::Point drag_start;
  double drag_az = 0, drag_el = 0;
#ifdef BW_HAVE_VIDEOIO
  cv::VideoWriter video;
#endif

  void resetView() {
    az = cfg.view_azimuth_deg;
    el = cfg.view_elevation_deg;
    dist = cfg.view_distance;
    follow = cfg.view_follow;
    if (have_last) target = last.T_w_i.t;
  }

  // Free camera movement (WASD + E/C): moves the orbit center, view direction kept.
  // One press moves view_move_step * view distance; uppercase (Shift) moves 5x.
  // Returns true if the key was a movement key.
  bool moveKey(int key) {
    const char k = static_cast<char>(std::tolower(key));
    if (k != 'w' && k != 's' && k != 'a' && k != 'd' && k != 'e' && k != 'c') return false;
    const double a = az * M_PI / 180.0;
    const Vec3 fwd(-std::cos(a), -std::sin(a), 0);  // viewing direction, kept level
    const Vec3 right(-std::sin(a), std::cos(a), 0);
    Vec3 dir = Vec3::Zero();
    if (k == 'w') dir = fwd;
    if (k == 's') dir = -fwd;
    if (k == 'd') dir = right;
    if (k == 'a') dir = -right;
    if (k == 'e') dir = Vec3::UnitZ();
    if (k == 'c') dir = -Vec3::UnitZ();
    const double fast = std::isupper(key) ? 5.0 : 1.0;
    follow = false;  // otherwise the view snaps back to the current pose
    target += fast * cfg.view_move_step * std::max(dist, 0.1) * dir;
    return true;
  }

  // returns false if the window should close
  bool handleKey(int key) {
    if (key < 0) return true;
    key &= 0xFF;
    if (key == 'q' || key == 27) return false;
    if (moveKey(key)) return true;
    if (key == 'f') follow = !follow;
    if (key == 'r') resetView();
    if (key == '+' || key == '=') dist *= 0.8;
    if (key == '-' || key == '_') dist *= 1.25;
    if (key == ' ') paused = !paused;
    return true;
  }

  // Fit the view to the whole IMU trajectory (used for the final image).
  void fitView() {
    if (traj_imu.empty()) return;
    Vec3 lo = traj_imu.front(), hi = traj_imu.front();
    for (const Vec3& p : traj_imu) {
      lo = lo.cwiseMin(p);
      hi = hi.cwiseMax(p);
    }
    target = 0.5 * (lo + hi);
    const double radius = std::max(0.5 * (hi - lo).norm(), 0.5);
    dist = 1.15 * radius / std::tan(0.5 * cfg.view_fov_deg * M_PI / 180.0) + radius;
    follow = false;
  }

  // ---- 3D scene assembly -----------------------------------------------------------
  void addTriad(std::vector<Seg>& segs, const SE3& T, double len, int width) const {
    if (len <= 0 || width <= 0) return;
    segs.push_back({T.t, T.t + len * T.R.col(0), kAxisX, width});
    segs.push_back({T.t, T.t + len * T.R.col(1), kAxisY, width});
    segs.push_back({T.t, T.t + len * T.R.col(2), kAxisZ, width});
  }

  void addFrustum(std::vector<Seg>& segs, const SE3& T_w_c, int cam, int width) const {
    if (!cfg.show_cam_frustum || cam >= static_cast<int>(frusta.size())) return;
    const cv::Vec4d& f = frusta[cam];
    const double d = cfg.cam_frustum_depth;
    // image corners at depth d in the camera frame (x right, y down, z forward)
    const Vec3 c[4] = {T_w_c * Vec3(f[0] * d, f[2] * d, d), T_w_c * Vec3(f[1] * d, f[2] * d, d),
                       T_w_c * Vec3(f[1] * d, f[3] * d, d), T_w_c * Vec3(f[0] * d, f[3] * d, d)};
    const cv::Scalar& col = kCamColor[cam % 2];
    for (int k = 0; k < 4; k++) {
      segs.push_back({T_w_c.t, c[k], col, width});
      segs.push_back({c[k], c[(k + 1) % 4], col, width});
    }
  }

  void addPolyline(std::vector<Seg>& segs, const std::vector<Vec3>& pts, const cv::Scalar& col,
                   int width) const {
    for (size_t k = 1; k < pts.size(); k++) segs.push_back({pts[k - 1], pts[k], col, width});
  }

  void buildScene(std::vector<Seg>& segs, std::vector<Dot>& dots, std::vector<Label>& labels) const {
    // ground grid on the world z = 0 plane (the height of the first IMU pose)
    if (cfg.show_grid && cfg.grid_step > 0 && cfg.grid_half_size > 0) {
      const double h = cfg.grid_half_size, s = cfg.grid_step;
      const Vec3 c(std::round(target.x() / s) * s, std::round(target.y() / s) * s, 0);
      const int n = static_cast<int>(std::round(h / s));
      for (int k = -n; k <= n; k++) {
        const cv::Scalar& col = (k % 5 == 0) ? kGridMajor : kGrid;
        segs.push_back({c + Vec3(k * s, -h, 0), c + Vec3(k * s, h, 0), col, 1});
        segs.push_back({c + Vec3(-h, k * s, 0), c + Vec3(h, k * s, 0), col, 1});
      }
    }
    // world axes at the origin
    addTriad(segs, SE3(), cfg.world_axis_length, cfg.world_axis_width);
    if (cfg.show_labels) labels.push_back({Vec3::Zero(), "world", kText});

    // trajectories (IMU trajectory is split where break_trajectory was set)
    for (size_t k = 1; k < traj_imu.size(); k++)
      if (!traj_break[k]) segs.push_back({traj_imu[k - 1], traj_imu[k], kImuTraj, cfg.trajectory_width});
    if (cfg.show_cam_trajectory)
      for (size_t c = 0; c < traj_cam.size(); c++)
        addPolyline(segs, traj_cam[c], kCamColor[c % 2], cfg.trajectory_width);
    for (const Vec3& p : keyframes) dots.push_back({p, kKeyframe, 2});

    // history triads
    for (const SE3& T : hist_imu) addTriad(segs, T, cfg.history_axis_length, cfg.history_axis_width);
    if (cfg.history_show_cameras)
      for (const auto& v : hist_cam)
        for (const SE3& T : v) addTriad(segs, T, cfg.history_axis_length, cfg.history_axis_width);

    // IMU preintegration: IMU-rate predicted path of the last intervals
    for (size_t k = 0; k < preint_paths.size(); k++) {
      const auto& path = preint_paths[k];
      for (size_t j = 1; j < path.size(); j++)
        segs.push_back({path[j - 1].t, path[j].t, kPreint, cfg.preint_path_width});
      if (!path.empty()) dots.push_back({path.back().t, kPreint, 3});
    }

    if (!have_last) return;
    // current interval: triads along the preintegration and at the predicted pose
    if (last.has_preint) {
      const auto& path = last.preint_path;
      if (cfg.preint_sample_every > 0)
        for (size_t j = 0; j < path.size(); j += cfg.preint_sample_every)
          addTriad(segs, path[j], cfg.preint_sample_axis_length, cfg.preint_sample_axis_width);
      addTriad(segs, last.T_w_i_preint, cfg.preint_axis_length, cfg.preint_axis_width);
      if (cfg.show_labels) labels.push_back({last.T_w_i_preint.t, "preint", kPreint});
    }
    // current optimized IMU pose and camera poses
    addTriad(segs, last.T_w_i, cfg.imu_axis_length, cfg.imu_axis_width);
    if (cfg.show_labels) labels.push_back({last.T_w_i.t, "IMU", kImuTraj});
    for (size_t c = 0; c < last.T_w_c.size(); c++) {
      addTriad(segs, last.T_w_c[c], cfg.cam_axis_length, cfg.cam_axis_width);
      addFrustum(segs, last.T_w_c[c], static_cast<int>(c), 1);
      if (cfg.show_labels)
        labels.push_back({last.T_w_c[c].t, "cam" + std::to_string(c), kCamColor[c % 2]});
    }
  }

  // ---- projection and drawing --------------------------------------------------------
  cv::Mat render() {
    const int W = std::max(cfg.window_width, 64), H = std::max(cfg.window_height, 64);
    cv::Mat img(H, W, CV_8UC3, kBackground);

    if (follow && have_last) target = last.T_w_i.t;

    // virtual camera: orbit around target, world z up
    const double a = az * M_PI / 180.0, e = el * M_PI / 180.0;
    const Vec3 eye = target + dist * Vec3(std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e));
    const Vec3 zc = (target - eye).normalized();                 // forward
    Vec3 xc = zc.cross(Vec3::UnitZ());                           // right
    if (xc.norm() < 1e-6) xc = Vec3::UnitX();
    xc.normalize();
    const Vec3 yc = zc.cross(xc);                                // down
    Mat3 R_c_w;
    R_c_w.row(0) = xc.transpose();
    R_c_w.row(1) = yc.transpose();
    R_c_w.row(2) = zc.transpose();
    const Vec3 t_c_w = -R_c_w * eye;

    const double f = 0.5 * W / std::tan(0.5 * cfg.view_fov_deg * M_PI / 180.0);
    const cv::Matx33d K(f, 0, 0.5 * W, 0, f, 0.5 * H, 0, 0, 1);

    std::vector<Seg> segs;
    std::vector<Dot> dots;
    std::vector<Label> labels;
    buildScene(segs, dots, labels);

    // transform into the viewer camera and clip against the view frustum (near plane +
    // 4 side planes, slightly larger than the image) so every projected point is on screen
    constexpr double kNear = 0.02;
    const double ax = 1.02 * 0.5 * W / f, ay = 1.02 * 0.5 * H / f;
    auto planeDist = [&](int k, const Vec3& p) {
      switch (k) {
        case 0: return p.z() - kNear;
        case 1: return ax * p.z() - p.x();
        case 2: return ax * p.z() + p.x();
        case 3: return ay * p.z() - p.y();
        default: return ay * p.z() + p.y();
      }
    };
    auto clipSegment = [&](Vec3& a, Vec3& b) {
      for (int k = 0; k < 5; k++) {
        const double da = planeDist(k, a), db = planeDist(k, b);
        if (da < 0 && db < 0) return false;
        if (da < 0) a = a + (b - a) * (da / (da - db));
        else if (db < 0) b = b + (a - b) * (db / (db - da));
      }
      return true;
    };
    auto inView = [&](const Vec3& p) {
      for (int k = 0; k < 5; k++)
        if (planeDist(k, p) < 0) return false;
      return true;
    };
    struct Item {
      int i0, i1;  // indices into pts (i1 < 0: dot / label)
      double depth;
      cv::Scalar color;
      int width;
      int kind;  // 0 segment, 1 dot
    };
    std::vector<cv::Point3d> pts;
    std::vector<Item> items;
    pts.reserve(2 * segs.size() + dots.size() + labels.size());
    items.reserve(segs.size() + dots.size());
    auto toCam = [&](const Vec3& p) { return Vec3(R_c_w * p + t_c_w); };
    auto push = [&](const Vec3& p) {
      pts.emplace_back(p.x(), p.y(), p.z());
      return static_cast<int>(pts.size()) - 1;
    };
    for (const Seg& s : segs) {
      Vec3 pa = toCam(s.a), pb = toCam(s.b);
      if (!clipSegment(pa, pb)) continue;
      const int i0 = push(pa), i1 = push(pb);
      items.push_back({i0, i1, 0.5 * (pa.z() + pb.z()), s.color, s.width, 0});
    }
    for (const Dot& d : dots) {
      const Vec3 p = toCam(d.p);
      if (!inView(p)) continue;
      items.push_back({push(p), -1, p.z(), d.color, d.radius, 1});
    }
    std::vector<int> label_idx(labels.size(), -1);
    for (size_t k = 0; k < labels.size(); k++) {
      const Vec3 p = toCam(labels[k].p);
      if (inView(p)) label_idx[k] = push(p);
    }

    // project with OpenCV (points are already in the viewer camera frame)
    std::vector<cv::Point2d> uv;
    if (!pts.empty())
      cv::projectPoints(pts, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), K, cv::noArray(), uv);

    // painter's algorithm: far primitives first
    std::sort(items.begin(), items.end(), [](const Item& x, const Item& y) { return x.depth > y.depth; });
    const cv::Rect2d big(-1.0 * W, -1.0 * H, 3.0 * W, 3.0 * H);  // safety net (all clipped already)
    for (const Item& it : items) {
      const cv::Point2d p0 = uv[it.i0];
      if (it.kind == 1) {
        if (big.contains(p0)) cv::circle(img, p0, it.width, it.color, cv::FILLED, cv::LINE_AA);
        continue;
      }
      cv::Point2d p1 = uv[it.i1];
      if (!big.contains(p0) || !big.contains(p1)) continue;
      cv::line(img, p0, p1, it.color, std::max(it.width, 1), cv::LINE_AA);
    }
    // labels: stacked downwards when they would overlap on screen
    std::vector<cv::Point2d> placed;
    for (size_t k = 0; k < labels.size(); k++) {
      if (label_idx[k] < 0) continue;
      cv::Point2d p = uv[label_idx[k]] + cv::Point2d(8, -8);
      if (!big.contains(p)) continue;
      for (bool moved = true; moved;) {
        moved = false;
        for (const auto& q : placed)
          if (std::abs(p.x - q.x) < 45 && std::abs(p.y - q.y) < 15) {
            p.y = q.y + 15;
            moved = true;
          }
      }
      placed.push_back(p);
      cv::putText(img, labels[k].text, p, cv::FONT_HERSHEY_SIMPLEX, 0.45, labels[k].color, 1,
                  cv::LINE_AA);
    }
    drawHud(img);
    return img;
  }

  void drawHud(cv::Mat& img) const {
    auto text = [&](const std::string& s, cv::Point p, const cv::Scalar& c, double scale = 0.5) {
      cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, 1, cv::LINE_AA);
    };
    int y = 22;
    if (have_last) {
      std::ostringstream ss;
      ss << std::fixed << std::setprecision(2) << "t = " << (last.t_ns - t_first_ns) * 1e-9 << " s   frame "
         << frame_count << (last.is_keyframe ? "   [keyframe]" : "");
      text(ss.str(), {12, y}, kText);
      y += 20;
      std::ostringstream sp;
      sp << std::fixed << std::setprecision(3) << "IMU p_w = [" << last.T_w_i.t.x() << ", "
         << last.T_w_i.t.y() << ", " << last.T_w_i.t.z() << "] m";
      text(sp.str(), {12, y}, kText);
      y += 20;
      if (last.has_preint) {
        // how far the optimization moved the IMU-predicted pose
        const double dp = (last.T_w_i_preint.t - last.T_w_i.t).norm();
        const double dr = logSO3(last.T_w_i.R * last.T_w_i_preint.R.transpose()).norm() * 180 / M_PI;
        std::ostringstream sd;
        sd << std::fixed << std::setprecision(1) << "preint vs optimized: " << dp * 1000 << " mm, "
           << std::setprecision(3) << dr << " deg";
        text(sd.str(), {12, y}, kPreint);
        y += 20;
      }
    }
    if (cfg.show_legend) {
      const int x0 = img.cols - 220;
      int yl = 22;
      auto entry = [&](const cv::Scalar& c, const std::string& s, bool dot = false) {
        if (dot)
          cv::circle(img, {x0 + 12, yl - 4}, 4, c, cv::FILLED, cv::LINE_AA);
        else
          cv::line(img, {x0, yl - 4}, {x0 + 24, yl - 4}, c, 3, cv::LINE_AA);
        text(s, {x0 + 32, yl}, kText, 0.45);
        yl += 18;
      };
      entry(kAxisX, "X axis");
      entry(kAxisY, "Y axis");
      entry(kAxisZ, "Z axis");
      entry(kImuTraj, "IMU trajectory");
      for (size_t c = 0; c < traj_cam.size(); c++) entry(kCamColor[c % 2], "cam" + std::to_string(c));
      if (!preint_paths.empty() || (have_last && last.has_preint)) entry(kPreint, "IMU preintegration");
      if (!keyframes.empty()) entry(kKeyframe, "keyframe", true);
    }
    if (window_open) {
      const cv::Scalar help(160, 160, 160);
      text("W/S A/D: move   E/C: up/down   (Shift: 5x)   drag: rotate   wheel / + -: zoom",
           {12, img.rows - 32}, help, 0.45);
      text("f: follow" + std::string(follow ? " (on)" : " (off)") +
               "   r: reset view   space: pause   q / ESC: close",
           {12, img.rows - 12}, help, 0.45);
      if (paused) text("PAUSED", {12, img.rows - 54}, kPreint, 0.6);
    }
  }

  // ---- window handling ---------------------------------------------------------------
#ifdef BW_HAVE_HIGHGUI
  static void onMouse(int event, int x, int y, int flags, void* userdata) {
    auto* self = static_cast<Impl*>(userdata);
    if (event == cv::EVENT_LBUTTONDOWN) {
      self->dragging = true;
      self->drag_start = {x, y};
      self->drag_az = self->az;
      self->drag_el = self->el;
    } else if (event == cv::EVENT_LBUTTONUP) {
      self->dragging = false;
    } else if (event == cv::EVENT_MOUSEMOVE && self->dragging) {
      self->az = self->drag_az - 0.3 * (x - self->drag_start.x);
      self->el = std::clamp(self->drag_el + 0.3 * (y - self->drag_start.y), -89.0, 89.0);
    } else if (event == cv::EVENT_MOUSEWHEEL) {
      self->dist *= cv::getMouseWheelDelta(flags) > 0 ? 0.9 : 1.1;
    }
  }

  bool windowVisible() const {
    return cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) >= 1;
  }

  void closeWindow() {
    cv::destroyWindow(kWindowName);
    window_open = false;
    closed_by_user = true;
  }

  // show img, process input; while paused keep re-rendering so the view can be rotated
  void showAndInteract(const cv::Mat& img) {
    cv::imshow(kWindowName, img);
    if (!handleKey(cv::waitKey(std::max(cfg.wait_ms, 1))) || !windowVisible()) {
      closeWindow();
      return;
    }
    while (paused && window_open) {
      cv::imshow(kWindowName, render());
      if (!handleKey(cv::waitKey(30)) || !windowVisible()) closeWindow();
    }
  }
#endif
};

// ---------------------------------------------------------------------------------
// Public interface
// ---------------------------------------------------------------------------------
PoseVisualizer::PoseVisualizer(const VizConfig& cfg, const std::string& out_dir)
    : impl_(std::make_unique<Impl>()) {
  impl_->cfg = cfg;
  impl_->out_dir = out_dir;
  impl_->resetView();
#ifdef BW_HAVE_HIGHGUI
  bool show = cfg.show_window;
#if defined(__linux__)
  if (show && !std::getenv("DISPLAY") && !std::getenv("WAYLAND_DISPLAY")) {
    std::cout << "pose viz: no display found, window disabled (images are still saved)" << std::endl;
    show = false;
  }
#endif
  if (show) {
    cv::namedWindow(kWindowName, cv::WINDOW_AUTOSIZE);
    cv::setMouseCallback(kWindowName, &Impl::onMouse, impl_.get());
    impl_->window_open = true;
  }
#else
  if (cfg.show_window)
    std::cout << "pose viz: OpenCV highgui not available, window disabled" << std::endl;
#endif
#ifdef BW_HAVE_VIDEOIO
  if (cfg.save_video && !out_dir.empty()) {
    const std::string path = (std::filesystem::path(out_dir) / "pose_viz.avi").string();
    impl_->video.open(path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), cfg.video_fps,
                      cv::Size(cfg.window_width, cfg.window_height));
    if (!impl_->video.isOpened()) std::cerr << "pose viz: cannot open video " << path << std::endl;
  }
#else
  if (cfg.save_video) std::cout << "pose viz: OpenCV videoio not available, no video" << std::endl;
#endif
}

PoseVisualizer::~PoseVisualizer() = default;

void PoseVisualizer::setCameras(const Calibration& calib) {
  impl_->frusta.clear();
  for (int c = 0; c < calib.num_cams; c++) {
    const Camera& k = calib.cam[c];
    if (k.fx <= 0 || k.fy <= 0) {
      impl_->frusta.emplace_back(-0.5, 0.5, -0.4, 0.4);
      continue;
    }
    // pinhole approximation of the image borders at depth 1
    impl_->frusta.emplace_back(-k.cx / k.fx, (k.width - k.cx) / k.fx, -k.cy / k.fy,
                               (k.height - k.cy) / k.fy);
  }
}

bool PoseVisualizer::addFrame(const VizFrame& f) {
  Impl& s = *impl_;
  if (!s.have_last) s.t_first_ns = f.t_ns;
  s.last = f;
  s.have_last = true;
  s.frame_count++;

  s.traj_imu.push_back(f.T_w_i.t);
  s.traj_break.push_back(f.break_trajectory);
  if (s.traj_cam.size() < f.T_w_c.size()) s.traj_cam.resize(f.T_w_c.size());
  for (size_t c = 0; c < f.T_w_c.size(); c++) s.traj_cam[c].push_back(f.T_w_c[c].t);
  if (f.is_keyframe) s.keyframes.push_back(f.T_w_i.t);
  if (s.cfg.history_every > 0 && (s.frame_count - 1) % s.cfg.history_every == 0) {
    s.hist_imu.push_back(f.T_w_i);
    s.hist_cam.push_back(f.T_w_c);
  }
  if (f.has_preint && !f.preint_path.empty()) {
    s.preint_paths.push_back(f.preint_path);
    while (static_cast<int>(s.preint_paths.size()) > std::max(s.cfg.preint_history, 1))
      s.preint_paths.pop_front();
  }

  const bool draw = s.cfg.draw_every <= 1 || (s.frame_count - 1) % s.cfg.draw_every == 0;
  bool need_image = draw && s.window_open;
#ifdef BW_HAVE_VIDEOIO
  need_image = need_image || (draw && s.video.isOpened());
#endif
  if (!need_image) return !s.closed_by_user;

  const cv::Mat img = render();
#ifdef BW_HAVE_VIDEOIO
  if (s.video.isOpened()) s.video.write(img);
#endif
#ifdef BW_HAVE_HIGHGUI
  if (s.window_open) s.showAndInteract(img);
#endif
  return !s.closed_by_user;
}

cv::Mat PoseVisualizer::render() { return impl_->render(); }

bool PoseVisualizer::handleKey(int key) { return impl_->handleKey(key); }

void PoseVisualizer::finish() {
  Impl& s = *impl_;
#ifdef BW_HAVE_VIDEOIO
  if (s.video.isOpened()) s.video.release();
#endif
  if (s.traj_imu.empty()) return;
  s.fitView();
  if (s.cfg.save_final_image && !s.out_dir.empty()) {
    const std::string path = (std::filesystem::path(s.out_dir) / "pose_viz.png").string();
    if (cv::imwrite(path, render())) std::cout << "Pose visualization: " << path << std::endl;
  }
#ifdef BW_HAVE_HIGHGUI
  // keep the final view open for inspection until q / ESC / window closed
  if (s.window_open) {
    std::cout << "pose viz: press q or ESC in the viewer window to exit" << std::endl;
    s.paused = false;
    while (s.window_open) {
      cv::imshow(kWindowName, render());
      if (!s.handleKey(cv::waitKey(30)) || !s.windowVisible()) s.closeWindow();
    }
  }
#endif
}

}  // namespace bw
