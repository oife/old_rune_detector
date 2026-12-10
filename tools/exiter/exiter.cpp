#include "exiter.hpp"

#include <csignal>
#include <stdexcept>

namespace tools
{
bool exit_ = false;
bool exiter_inited_ = false;

Exiter::Exiter()
{
  if (exiter_inited_) throw std::runtime_error("Multiple Exiter instances!");
  std::signal(SIGINT, [](int) { exit_ = true; });//监听器，监听SIGINT（终端终止，如ctrl+C）信号
  exiter_inited_ = true;
}

bool Exiter::exit() const { return exit_; }

}  // namespace tools