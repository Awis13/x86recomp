#pragma once
// What a port draws over the presented frame besides the one overlay
// bitmap (achievements.h): a few pictures, each with its own opacity, and
// the frame under them blurred, paler and darker towards the edges.
//
// Nothing is installed here: until a port calls SetPresentLayers and
// SetPresentDim, the frame is presented as it is.

#include <cstdint>

namespace recomp {

// Premultiplied RGBA, tightly packed, top row first. The same `serial` for
// the same layer index means the same pixels as in the last call (they are
// not read again then).
struct PresentLayer {
  const uint8_t* rgba = nullptr;
  int width = 0, height = 0;
  int x = 0, y = 0;  // top-left, in the presented picture's pixels
  uint64_t serial = 0;
  float alpha = 1;
};
constexpr int kPresentLayers = 4;

// Called on the encoding thread at every present, with the size of the
// picture as shown (without black bars). Fills up to kPresentLayers and
// returns how many; the pixels stay valid until the next call.
using PresentLayersFn = int (*)(int picture_w, int picture_h, PresentLayer* out);
void SetPresentLayers(PresentLayersFn fn);
PresentLayersFn PresentLayers();

// The frame under the layers: 0 as it is, 1 blurred and darkened. With an
// upscaler or TAA it is the scene alone, before the game draws its HUD on
// it; else the frame as a whole but an ellipse (its centre and radii in
// parts of the picture; no ellipse with a radius of 0).
struct PresentDim {
  float amount = 0;
  float keep_x = 0, keep_y = 0, keep_rx = 0, keep_ry = 0;
};
void SetPresentDim(const PresentDim& dim);
PresentDim PresentDimNow();

}  // namespace recomp
