// Basalt-Win: 3D pose visualization drawn with OpenCV (no VTK / cv::viz needed).
//
// Draws, in the VIO world frame (z up):
//   * the optimized IMU (body) pose T_w_i of every frame (trajectory + axis triad),
//   * every camera pose T_w_c = T_w_i * T_i_c (triad + optional frustum),
//   * the IMU preintegration: the IMU-rate poses predicted from the previous
//     optimized state over the last interval, and the predicted pose at the new
//     frame (before the optimization corrects it),
//   * a ground grid and the world axes.
// Axis colors: X red, Y green, Z blue. Lengths/widths come from a key: value
// config file (config/viz_config.txt).
//
// The scene is rendered by an orbiting virtual pinhole camera: points are
// transformed and near-plane clipped, projected with cv::projectPoints and drawn
// with cv::line / cv::circle / cv::putText. A window (highgui) and a video
// (videoio) are optional; without them the visualizer still writes PNG images.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "bw/config.h"
#include "bw/lie.h"

namespace bw {

struct VizConfig {
  // --- axis triads: length in meters, line width in pixels
  double world_axis_length = 0.5;
  int world_axis_width = 2;
  double imu_axis_length = 0.30;
  int imu_axis_width = 3;
  double cam_axis_length = 0.20;
  int cam_axis_width = 2;
  double preint_axis_length = 0.25;  // pose predicted by IMU preintegration at the new frame
  int preint_axis_width = 2;
  double preint_sample_axis_length = 0.08;  // triads along the IMU-rate preintegration path
  int preint_sample_axis_width = 1;
  int preint_sample_every = 4;              // triad every N IMU samples (0 = off)
  double history_axis_length = 0.10;        // triads left behind along the trajectory
  int history_axis_width = 1;
  int history_every = 20;                   // every N frames (0 = off)
  bool history_show_cameras = false;        // also leave camera triads in the history

  // --- other elements
  bool show_cam_frustum = true;
  double cam_frustum_depth = 0.15;  // m
  int trajectory_width = 1;
  bool show_cam_trajectory = true;
  int preint_history = 30;          // number of past preintegration intervals kept on screen
  int preint_path_width = 2;
  bool show_grid = true;
  double grid_half_size = 10;       // m
  double grid_step = 1;             // m
  bool show_labels = true;
  bool show_legend = true;

  // --- view (orbit camera looking at the current IMU pose when follow is on)
  int window_width = 1280;
  int window_height = 800;
  double view_fov_deg = 60;
  double view_azimuth_deg = -135;   // around world z, 0 = looking from +x
  double view_elevation_deg = 30;
  double view_distance = 2.5;       // m
  bool view_follow = true;          // keep the current pose centered
  double view_move_step = 0.05;     // WASD / E C: move per key press, fraction of view distance

  // --- output
  bool show_window = true;          // needs OpenCV highgui and a display
  int wait_ms = 1;                  // cv::waitKey per rendered frame
  int draw_every = 1;               // render every N frames
  bool save_video = false;          // pose_viz.avi in the output folder (needs videoio)
  double video_fps = 20;
  bool save_final_image = true;     // pose_viz.png: whole trajectory at the end

  bool load(const std::string& path);  // optional key: value overrides
};

// Everything the visualizer needs for one camera frame.
struct VizFrame {
  int64_t t_ns = 0;
  SE3 T_w_i;                     // optimized IMU pose
  std::vector<SE3> T_w_c;        // optimized camera poses (T_w_i * T_i_c), one per camera
  bool has_preint = false;
  SE3 T_w_i_preint;              // IMU pose predicted by preintegration at t_ns
  std::vector<SE3> preint_path;  // predicted IMU poses at every IMU sample of the interval
  bool is_keyframe = false;
  bool break_trajectory = false;  // do not connect this pose to the previous one (e.g. a reset)
};

class PoseVisualizer {
 public:
  // out_dir: folder for pose_viz.png / pose_viz.avi (empty = nothing is saved)
  explicit PoseVisualizer(const VizConfig& cfg, const std::string& out_dir = "");
  ~PoseVisualizer();

  // Camera intrinsics, used to draw the camera frusta (optional).
  void setCameras(const Calibration& calib);
  // Add a frame and (every draw_every frames) render / show / record it.
  // Returns false once the user closed the window with q / ESC (the VIO keeps running).
  bool addFrame(const VizFrame& f);
  // Fit the view to the whole trajectory, save pose_viz.png and, if a window is
  // open, keep it open for inspection until q / ESC.
  void finish();

  // Render the current scene with the current view into a BGR image.
  cv::Mat render();
  // Apply a viewer key (as from cv::waitKey): W/S/A/D/E/C move (Shift = 5x), f follow,
  // r reset, + / - zoom, space pause. Returns false for q / ESC (close).
  bool handleKey(int key);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace bw
