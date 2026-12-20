// Basalt-Win: IMU-only dead reckoning with FIXED biases.
//
// Integrates the EuRoC IMU with the same preintegration code as the VIO
// (ImuPreintegration::integrate + predictState) but without any camera data and
// without the bias updates that the VIO bundle adjustment performs. The biases
// are chosen once at the start and never change, so the drift shows what the
// IMU alone does with a given bias.
//
// usage: bw_imu_only --dataset <EuRoC sequence> [--out dir] [--calib file] [--name N]
//                    [--init gt|static] [--start S] [--duration S] [--reset-every S]
//                    [--bias zero|gt|vio <frame_stats.csv>|manual]
//                    [--bias-gyro gx gy gz] [--bias-accel ax ay az] [--bias-at S]
//                    [--viz] [--viz-config file] [--viz-rate HZ]
//
//   --init gt        start from the ground-truth pose, velocity (default if GT exists);
//                    errors are then measured directly in the ground-truth frame
//   --init static    start at rest, roll/pitch from the accelerometer (like bw_vio),
//                    position 0, yaw arbitrary; only the aligned ATE is meaningful
//   --start S        skip the first S seconds (default 0)
//   --duration S     integrate S seconds (default: until the end of the data)
//   --reset-every S  restart from ground truth every S seconds (needs --init gt) to
//                    get many drift segments; biases stay fixed for the whole run
//   --bias zero      only the static calibration biases of the calib file (default)
//   --bias gt        EuRoC ground-truth biases at the start time (frozen)
//   --bias vio F     VIO-estimated biases at the start time, read from bw_vio's
//                    frame_stats.csv (frozen)
//   --bias-gyro / --bias-accel  manual residual biases (implies --bias manual)
//   --bias-at S      take the gt / vio bias at S seconds after the start of the data
//                    instead of at the integration start (negative = end of the data,
//                    e.g. the converged VIO bias); it is still frozen for the whole run
//   --viz            3D view of the IMU frame in the world frame only (IMU triad +
//                    trajectory, world axes, grid; no cameras). Settings from
//                    config/viz_config.txt (or --viz-config); --viz-rate sets how many
//                    poses per second are drawn (default 20, the IMU runs at 200 Hz)
//
// The bias passed to the preintegration is the RESIDUAL bias, i.e. what is left
// after Calibration::calibrateImu has subtracted calib_gyro_bias / calib_accel_bias
// (the same convention as the VIO state). Ground-truth biases are absolute, so the
// calibration biases are subtracted from them.
//
// Outputs (<out>/): trajectory_tum.txt (IMU rate), imu_only_errors.csv,
// imu_only_summary.txt.
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>

#include "bw/config.h"
#include "bw/dataset.h"
#include "bw/eval.h"
#include "bw/imu.h"
#include "bw/pose_viz.h"

using namespace bw;
namespace fs = std::filesystem;

namespace {

// Full EuRoC ground-truth state: p, q, v, b_w, b_a
struct GtState {
  int64_t t_ns = 0;
  Vec3 p = Vec3::Zero();
  Quat q = Quat::Identity();
  Vec3 v = Vec3::Zero();
  Vec3 bg = Vec3::Zero();
  Vec3 ba = Vec3::Zero();
};

std::vector<std::string> splitCsv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, ',')) out.push_back(tok);
  return out;
}

bool loadGtStates(const std::string& csv, std::vector<GtState>& gt) {
  std::ifstream f(csv);
  if (!f) return false;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto v = splitCsv(line);
    if (v.size() < 17) continue;
    GtState s;
    s.t_ns = std::stoll(v[0]);
    s.p = Vec3(std::stod(v[1]), std::stod(v[2]), std::stod(v[3]));
    s.q = Quat(std::stod(v[4]), std::stod(v[5]), std::stod(v[6]), std::stod(v[7])).normalized();
    s.v = Vec3(std::stod(v[8]), std::stod(v[9]), std::stod(v[10]));
    s.bg = Vec3(std::stod(v[11]), std::stod(v[12]), std::stod(v[13]));
    s.ba = Vec3(std::stod(v[14]), std::stod(v[15]), std::stod(v[16]));
    gt.push_back(s);
  }
  return !gt.empty();
}

// Linear / slerp interpolation of the ground-truth state (max gap 20 ms)
bool interpGt(const std::vector<GtState>& gt, int64_t t, GtState& out) {
  if (gt.empty() || t < gt.front().t_ns || t > gt.back().t_ns) return false;
  auto it = std::lower_bound(gt.begin(), gt.end(), t,
                             [](const GtState& s, int64_t x) { return s.t_ns < x; });
  if (it->t_ns == t) {
    out = *it;
    return true;
  }
  const GtState& b = *it;
  const GtState& a = *(it - 1);
  if (b.t_ns - a.t_ns > 20000000) return false;
  const double s = double(t - a.t_ns) / double(b.t_ns - a.t_ns);
  out.t_ns = t;
  out.p = (1 - s) * a.p + s * b.p;
  out.q = a.q.slerp(s, b.q);
  out.v = (1 - s) * a.v + s * b.v;
  out.bg = (1 - s) * a.bg + s * b.bg;
  out.ba = (1 - s) * a.ba + s * b.ba;
  return true;
}

// VIO bias estimate at time t from bw_vio's frame_stats.csv (last row with t_ns <= t)
bool loadVioBias(const std::string& csv, int64_t t, Vec3& bg, Vec3& ba) {
  std::ifstream f(csv);
  if (!f) return false;
  std::string line;
  if (!std::getline(f, line)) return false;
  const auto header = splitCsv(line);
  auto col = [&](const std::string& n) {
    auto it = std::find(header.begin(), header.end(), n);
    return it == header.end() ? -1 : static_cast<int>(it - header.begin());
  };
  const int ct = col("t_ns"), cg = col("bgx"), ca = col("bax");
  if (ct < 0 || cg < 0 || ca < 0) return false;
  bool found = false;
  while (std::getline(f, line)) {
    const auto v = splitCsv(line);
    if (static_cast<int>(v.size()) <= std::max(cg, ca) + 2) continue;
    if (found && std::stoll(v[ct]) > t) break;
    bg = Vec3(std::stod(v[cg]), std::stod(v[cg + 1]), std::stod(v[cg + 2]));
    ba = Vec3(std::stod(v[ca]), std::stod(v[ca + 1]), std::stod(v[ca + 2]));
    found = true;
  }
  return found;
}

bool loadImu(const std::string& csv, std::vector<ImuSample>& imu) {
  std::ifstream f(csv);
  if (!f) return false;
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    const auto v = splitCsv(line);
    if (v.size() < 7) continue;
    ImuSample s;
    s.t_ns = std::stoll(v[0]);
    s.gyro = Vec3(std::stod(v[1]), std::stod(v[2]), std::stod(v[3]));
    s.accel = Vec3(std::stod(v[4]), std::stod(v[5]), std::stod(v[6]));
    imu.push_back(s);
  }
  return imu.size() >= 2;
}

double rotErrDeg(const Mat3& R_est, const Mat3& R_gt) {
  return logSO3(R_gt.transpose() * R_est).norm() * 180.0 / M_PI;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_path, out_dir, name, init = "", bias_mode = "zero", vio_stats;
  std::string calib_path = std::string(BW_SOURCE_DIR) + "/config/euroc_ds_calib.txt";
  double start_s = 0, duration_s = -1, reset_every_s = -1;
  bool has_bias_at = false;
  bool viz_enabled = false;
  double viz_rate_hz = 20;
  std::string viz_config_path = std::string(BW_SOURCE_DIR) + "/config/viz_config.txt";
  double bias_at_s = 0;
  Vec3 manual_bg = Vec3::Zero(), manual_ba = Vec3::Zero();
  auto usage = []() {
    std::cerr << "usage: bw_imu_only --dataset <EuRoC sequence> [--out dir] [--calib file] [--name N]\n"
                 "       [--init gt|static] [--start S] [--duration S] [--reset-every S]\n"
                 "       [--bias zero|gt|vio <frame_stats.csv>] [--bias-gyro gx gy gz] "
                 "[--bias-accel ax ay az] [--bias-at S]\n"
                 "       [--viz] [--viz-config file] [--viz-rate HZ]\n";
  };
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        usage();
        std::exit(1);
      }
      return argv[++i];
    };
    auto next3 = [&]() { return Vec3(std::stod(next()), std::stod(next()), std::stod(next())); };
    if (a == "--dataset") dataset_path = next();
    else if (a == "--out") out_dir = next();
    else if (a == "--calib") calib_path = next();
    else if (a == "--name") name = next();
    else if (a == "--init") init = next();
    else if (a == "--start") start_s = std::stod(next());
    else if (a == "--duration") duration_s = std::stod(next());
    else if (a == "--reset-every") reset_every_s = std::stod(next());
    else if (a == "--bias-at") { bias_at_s = std::stod(next()); has_bias_at = true; }
    else if (a == "--viz") viz_enabled = true;
    else if (a == "--viz-config") { viz_config_path = next(); viz_enabled = true; }
    else if (a == "--viz-rate") { viz_rate_hz = std::stod(next()); viz_enabled = true; }
    else if (a == "--bias") {
      bias_mode = next();
      if (bias_mode == "vio") vio_stats = next();
    } else if (a == "--bias-gyro") { manual_bg = next3(); bias_mode = "manual"; }
    else if (a == "--bias-accel") { manual_ba = next3(); bias_mode = "manual"; }
    else { usage(); return 1; }
  }
  if (dataset_path.empty()) { usage(); return 1; }
  if (name.empty()) name = fs::path(dataset_path).filename().string();
  if (out_dir.empty()) out_dir = std::string(BW_SOURCE_DIR) + "/results/" + name + "_imu_only";
  fs::create_directories(out_dir);

  Calibration calib;
  if (!calib.load(calib_path)) return 1;
  // only IMU (+ ground truth) are needed, no images
  fs::path root(dataset_path);
  if (fs::exists(root / "mav0")) root /= "mav0";
  std::vector<ImuSample> imu;
  if (!loadImu((root / "imu0" / "data.csv").string(), imu)) {
    std::cerr << "cannot read " << (root / "imu0" / "data.csv").string() << "\n";
    return 1;
  }
  const std::string gt_csv = (root / "state_groundtruth_estimate0" / "data.csv").string();
  std::vector<GtState> gt;
  std::vector<GtPose> gt_poses;
  if (loadGtStates(gt_csv, gt)) loadEurocGroundTruth(gt_csv, gt_poses);
  std::cout << "Dataset: " << root.string() << "\n  imu samples: " << imu.size()
            << "\n  gt states: " << gt.size() << std::endl;
  if (init.empty()) init = gt.empty() ? "static" : "gt";
  if ((init == "gt" || bias_mode == "gt" || reset_every_s > 0) && gt.empty()) {
    std::cerr << "--init gt, --bias gt and --reset-every need ground truth "
                 "(state_groundtruth_estimate0/data.csv)\n";
    return 1;
  }
  if (init != "gt" && init != "static") { usage(); return 1; }
  if (reset_every_s > 0 && init != "gt") {
    std::cerr << "--reset-every needs --init gt\n";
    return 1;
  }

  // --- time range
  int64_t t_data0 = imu.front().t_ns, t_data1 = imu.back().t_ns;
  if (!gt.empty()) {
    t_data0 = std::max(t_data0, gt.front().t_ns);
    t_data1 = std::min(t_data1, gt.back().t_ns);
  }
  int64_t t0 = t_data0 + static_cast<int64_t>(start_s * 1e9);
  int64_t t_end = imu.back().t_ns;
  if (!gt.empty() && init == "gt") t_end = std::min(t_end, gt.back().t_ns);
  if (duration_s > 0) t_end = std::min(t_end, t0 + static_cast<int64_t>(duration_s * 1e9));
  if (t_end <= t0) {
    std::cerr << "empty time range\n";
    return 1;
  }

  // --- fixed residual biases (never updated)
  int64_t t_bias = t0;
  if (has_bias_at)
    t_bias = bias_at_s < 0 ? t_data1 : std::min(t_data1, t_data0 + static_cast<int64_t>(bias_at_s * 1e9));
  Vec3 bg = Vec3::Zero(), ba = Vec3::Zero();
  if (bias_mode == "gt") {
    GtState g0;
    if (!interpGt(gt, t_bias, g0)) { std::cerr << "no ground truth at the bias time\n"; return 1; }
    bg = g0.bg - calib.calib_gyro_bias;
    ba = g0.ba - calib.calib_accel_bias;
  } else if (bias_mode == "vio") {
    if (!loadVioBias(vio_stats, t_bias, bg, ba)) {
      std::cerr << "cannot read VIO biases from " << vio_stats << "\n";
      return 1;
    }
  } else if (bias_mode == "manual") {
    bg = manual_bg;
    ba = manual_ba;
  } else if (bias_mode != "zero") {
    usage();
    return 1;
  }

  const Vec3 g(0, 0, -calib.gravity);
  const Vec3 accel_cov = calib.discreteAccelNoiseStd().array().square();
  const Vec3 gyro_cov = calib.discreteGyroNoiseStd().array().square();
  auto calibrated = [&](ImuSample s) {
    calib.calibrateImu(s.gyro, s.accel);
    return s;
  };

  std::cout << std::fixed << std::setprecision(6) << "IMU-only integration, init " << init
            << ", bias " << bias_mode << " (fixed, taken at "
            << std::setprecision(1) << (t_bias - t_data0) * 1e-9 << " s)" << std::setprecision(6)
            << "\n  bg = " << bg.transpose()
            << "\n  ba = " << ba.transpose() << "\n  " << (t_end - t0) * 1e-9 << " s from t = "
            << t0 << std::endl;

  // --- optional viewer: IMU frame in the world frame only (no cameras, no preintegration)
  std::unique_ptr<PoseVisualizer> viz;
  if (viz_enabled) {
    VizConfig vc;
    if (!vc.load(viz_config_path))
      std::cout << "Using built-in viz config (no " << viz_config_path << ")\n";
    vc.show_cam_trajectory = false;
    vc.show_cam_frustum = false;
    viz = std::make_unique<PoseVisualizer>(vc, out_dir);
  }
  const int64_t viz_step_ns = viz_rate_hz > 0 ? static_cast<int64_t>(1e9 / viz_rate_hz) : 0;
  int64_t viz_last_ns = 0;
  auto vizPose = [&](const NavState& st, bool new_segment) {
    if (!viz) return;
    if (!new_segment && st.t_ns - viz_last_ns < viz_step_ns) return;
    VizFrame f;
    f.t_ns = st.t_ns;
    f.T_w_i = st.T_w_i;  // T_w_c stays empty: only the IMU frame is drawn
    f.break_trajectory = new_segment;
    viz->addFrame(f);
    viz_last_ns = st.t_ns;
  };

  // --- integrate segment by segment
  const int64_t seg_ns = reset_every_s > 0 ? static_cast<int64_t>(reset_every_s * 1e9) : (t_end - t0);
  std::vector<GtPose> traj;
  std::ofstream err_csv((fs::path(out_dir) / "imu_only_errors.csv").string());
  err_csv << "t_ns,segment,elapsed_s,px,py,pz,gt_px,gt_py,gt_pz,pos_err_m,rot_err_deg,vel_err_mps\n";
  err_csv << std::setprecision(9);
  struct SegEnd { double elapsed, pos, rot, vel; };
  std::vector<SegEnd> seg_ends;
  // errors at fixed elapsed times (averaged over segments)
  const std::vector<double> marks = {0.5, 1, 2, 5, 10, 20, 30, 60};
  std::vector<std::vector<double>> pos_at(marks.size()), rot_at(marks.size());

  size_t idx = 0;
  int seg = 0;
  for (int64_t ts = t0; ts < t_end; ts += seg_ns, seg++) {
    const int64_t te = std::min(ts + seg_ns, t_end);
    // initial state
    NavState s;
    s.t_ns = ts;
    if (init == "gt") {
      GtState g0;
      if (!interpGt(gt, ts, g0)) continue;
      s.T_w_i = SE3(g0.q, g0.p);
      s.vel_w_i = g0.v;
    } else {
      // at rest: roll/pitch from the mean accelerometer over 0.1 s, like bw_vio
      Vec3 acc = Vec3::Zero();
      int n = 0;
      for (size_t k = 0; k < imu.size() && imu[k].t_ns < ts + 100000000; k++)
        if (imu[k].t_ns >= ts) {
          acc += calibrated(imu[k]).accel;
          n++;
        }
      if (n == 0) { std::cerr << "no IMU samples at start\n"; return 1; }
      s.T_w_i.R = Quat::FromTwoVectors(acc / n, Vec3::UnitZ()).toRotationMatrix();
    }
    s.bias_gyro = bg;
    s.bias_accel = ba;
    traj.push_back({s.t_ns, s.T_w_i});
    vizPose(s, true);

    while (idx < imu.size() && imu[idx].t_ns <= ts) idx++;
    size_t mark = 0;
    SegEnd last{0, 0, 0, 0};
    // each sample: preintegrate one step with the fixed bias, then predict
    // (zero-order hold over (t_prev, t_sample], same as bw_vio)
    while (idx < imu.size() && imu[idx].t_ns <= te) {
      ImuPreintegration step(s.t_ns, bg, ba);
      step.integrate(calibrated(imu[idx]), accel_cov, gyro_cov);
      NavState next;
      step.predictState(s, g, next);
      s = next;  // biases are copied unchanged
      idx++;
      traj.push_back({s.t_ns, s.T_w_i});
      vizPose(s, false);

      const double el = (s.t_ns - ts) * 1e-9;
      GtState gs;
      if (init == "gt" && interpGt(gt, s.t_ns, gs)) {
        const double ep = (s.T_w_i.t - gs.p).norm();
        const double er = rotErrDeg(s.T_w_i.R, gs.q.toRotationMatrix());
        const double ev = (s.vel_w_i - gs.v).norm();
        err_csv << s.t_ns << "," << seg << "," << el << "," << s.T_w_i.t.x() << "," << s.T_w_i.t.y()
                << "," << s.T_w_i.t.z() << "," << gs.p.x() << "," << gs.p.y() << "," << gs.p.z() << ","
                << ep << "," << er << "," << ev << "\n";
        while (mark < marks.size() && el >= marks[mark]) {
          pos_at[mark].push_back(ep);
          rot_at[mark].push_back(er);
          mark++;
        }
        last = {el, ep, er, ev};
      }
    }
    if (init == "gt") seg_ends.push_back(last);
  }

  // --- outputs
  const std::string traj_file = (fs::path(out_dir) / "trajectory_tum.txt").string();
  saveTum(traj_file, traj);
  std::ostringstream sum;
  sum << std::fixed << std::setprecision(3);
  sum << "IMU-only dead reckoning (fixed biases, no bundle adjustment)\n"
      << "dataset: " << root.string() << "\ninit: " << init << "   bias: " << bias_mode
      << "\nbg: " << bg.transpose() << "\nba: " << ba.transpose()
      << "\nduration: " << (t_end - t0) * 1e-9 << " s   segments: " << seg << "\n";
  if (init == "gt") {
    sum << "\nerror vs elapsed time since (re)start, mean over segments:\n"
        << "  elapsed_s   pos_err_m   rot_err_deg   segments\n";
    for (size_t m = 0; m < marks.size(); m++) {
      if (pos_at[m].empty()) continue;
      double p = 0, r = 0;
      for (double x : pos_at[m]) p += x;
      for (double x : rot_at[m]) r += x;
      sum << std::setw(11) << marks[m] << std::setw(12) << p / pos_at[m].size() << std::setw(14)
          << r / rot_at[m].size() << std::setw(11) << pos_at[m].size() << "\n";
    }
    if (!seg_ends.empty()) {
      double p = 0;
      for (const auto& e : seg_ends) p += e.pos;
      sum << "\nend of segment (" << seg_ends.front().elapsed << " s): mean pos error "
          << p / seg_ends.size() << " m, first segment " << seg_ends.front().pos << " m / "
          << seg_ends.front().rot << " deg / " << seg_ends.front().vel << " m/s\n";
    }
  }
  if (!gt_poses.empty() && reset_every_s <= 0) {
    // aligned ATE (meaningful also for --init static, whose world frame differs)
    const EvalResult ev = evaluateTrajectory(traj, gt_poses);
    if (ev.ate_se3.count > 0)
      sum << "\nATE after SE3 alignment: rmse " << ev.ate_se3.rmse << " m, max " << ev.ate_se3.max
          << " m (" << ev.ate_se3.count << " poses)\n";
  }
  std::cout << "\n" << sum.str() << "\nTrajectory: " << traj_file << "\nErrors: "
            << (fs::path(out_dir) / "imu_only_errors.csv").string() << std::endl;
  std::ofstream((fs::path(out_dir) / "imu_only_summary.txt").string()) << sum.str();
  if (viz) viz->finish();  // pose_viz.png; an open window stays until q / ESC
  return 0;
}
