#pragma once
// Window state shared between user32_window.cpp and other HLE modules
// (ddraw needs the SDL window behind an HWND).

#include <SDL3/SDL.h>

#include <cstdint>
#include <string>
#include <vector>

#include "runtime/hle/display_modes.h"

namespace recomp {

// <ID>_BACKGROUND=1 (used for automated test runs): never move or hide the
// host pointer, don't take focus when the window appears, and answer
// message boxes with their default button.
bool Background();

// The SDL window behind a top-level HWND, or nullptr.
SDL_Window* SdlWindowFor(uint32_t hwnd);
// SDL's relative mouse mode on `w` (the exclusive or clipped mouse). On
// iOS the pointer is also hidden while it is on: SDL hides it there only for
// SDL_HideCursor, and iPadOS does not always lock it to the app.
void SetRelativeMouse(SDL_Window* w, bool on);

// HDCs: GetDC(hwnd) returns DcForWindow(hwnd); WindowForDc maps it back
// (0 for the screen DC or anything else).
uint32_t DcForWindow(uint32_t hwnd);
uint32_t WindowForDc(uint32_t hdc);

// Whether the caller is the guest's main thread (the one SDL's video and
// events belong to).
bool OnMainThread();

// Ensures SDL video is initialised (main thread only).
void EnsureSdlVideo();

// Pumps SDL events into the guest message queues. Main thread only;
// called from PeekMessage/GetMessage and long waits.
void PumpHostEvents();
// The same, at most once every 250 us, before the guest reads DirectInput,
// XInput or key state: what arrived while the last frame was waited for is
// read by this one. With RECOMP_LOW_LATENCY=1 only; otherwise does nothing.
void PumpHostEventsIfStale();

// Games that link SDL2 themselves (recomp_sdl2): an SDL2 window is an
// HWND too, so Win32 and DXGI calls on the HWND the game gets from
// SDL_GetWindowWMInfo reach its SDL window. size is the client area in
// pixels; flags are SDL3 window flags added to the runtime's own.
uint32_t CreateSdl2Window(const std::string& title_utf8, int w, int h, SDL_WindowFlags flags,
                          SDL_Window** sdl);
void DestroySdl2Window(uint32_t hwnd);
// An SDL2 game owns the host event stream: once a sink is set,
// PumpHostEvents hands it every event instead of turning them into
// window messages (input filtering for background runs still applies).
void SetHostEventSink(void (*sink)(const SDL_Event&));

// DirectDraw exclusive mode on hwnd: the SDL window's client area is the
// display mode (w x h) and the game's own window placement (MoveWindow,
// minimize/restore on deactivation) is bookkeeping only, as it would be
// behind a fullscreen exclusive surface on Windows. w = 0 ends it.
void SetExclusiveMode(uint32_t hwnd, int w, int h);

// Shows hwnd without activating it, as SetWindowPos with SWP_SHOWWINDOW |
// SWP_NOACTIVATE does. Direct3D 9 does this to the device window when it
// goes fullscreen; games may leave that window hidden until then.
void ShowWindowNoActivate(uint32_t hwnd);

// The size of hwnd's client area as the game sees it (in exclusive mode,
// the display mode): what its frames are drawn at. The host window may
// differ (fullscreen, or resized by the window manager); present fits the
// frame into it (gfx::FitRect) and the pointer is mapped back.
void ClientAreaSize(uint32_t hwnd, int* w, int* h);

// The display mode sizes games can switch to, smallest first: the classic
// 4:3 and 5:4 ones, common wide ones and the desktop's own size, up to the
// desktop's size (EnumDisplaySettings, ChangeDisplaySettings, DirectDraw's
// EnumDisplayModes), and the sizes the port adds with
// <ID>_DISPLAY_EXTRA_MODES (hle/display_modes.h).
std::vector<ModeSize> DisplayModeSizes();

}  // namespace recomp
