#pragma once
// Mode 6 is the public advance. Other modes keep the arithmetic controls
// used for the paired CPU study. They share the same material return.
#ifndef CONT_MODE
#define CONT_MODE 6
#endif
#if CONT_MODE < 0 || CONT_MODE > 6
#error "Invalid CONT_MODE"
#endif
#define CONT_EXTENT
#define CONT_SAME_CLOCK
#define CONT_BOUNDARY
#if CONT_MODE == 0
#define CONT_FULL_FIELD
#endif
#if CONT_MODE < 2
#define CONT_DIRECT_EDGE
#endif
#if CONT_MODE == 6
#define CONT_POLAR
#endif
#if CONT_MODE >= 3 && CONT_MODE <= 5
#define CONT_ADVECT
#endif
#if CONT_MODE >= 4 && CONT_MODE <= 5
#define CONT_COMPACT
#endif
#if CONT_MODE == 5
#define CONT_PACKED
#endif
