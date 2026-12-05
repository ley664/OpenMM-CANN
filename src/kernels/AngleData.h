#pragma once
namespace cann {
struct AngleParameters { int first, center, last; float angle, stiffness; };
struct PeriodicBox { float vectors[3][3]; };
}
