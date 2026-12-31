//  (C) Copyright Sayan Samanta 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef REVERSE_MODE_AUTODIFF_MULTI_SWEEP_HPP
#define REVERSE_MODE_AUTODIFF_MULTI_SWEEP_HPP

#include <boost/math/differentiation/detail/reverse_mode_autodiff_memory_management.hpp>
#include <boost/math/tools/config.hpp>
#ifndef BOOST_MATH_BUILD_MODULE
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>
#endif

BOOST_MATH_NAMESPACE_BEGIN
namespace differentiation {
namespace reverse_mode {

template<typename RealType, size_t DerivativeOrder, size_t buffer_size>
class gradient_tape;
template<typename RealType, size_t DerivativeOrder>
class gradient_node;
template<typename RealType, size_t DerivativeOrder>
class rvar;
template<typename RealType, size_t DerivativeOrder>
gradient_tape<RealType, DerivativeOrder, BOOST_MATH_BUFFER_SIZE> &get_active_tape();

namespace detail {
/** @brief the gradients of several outputs on the order 1 tape, for a built-in floating point type.
 *  A sweep carries the adjoints of several outputs, one in each lane, in a buffer indexed like the nodes.
 *  Every lane does the arithmetic of a sweep of its own, in the same order, so the results are the same.
 *  There is a sweep for each width in a table; which one is next depends on how full the last one was. */
template<typename RealType>
class multi_sweep
{
    using node = gradient_node<RealType, 1>;
    // A sweep of the outputs from `first` on. Returns the share of lanes in use, those not 0.
    using sweep_function = double (multi_sweep::*)(size_t first);
    static constexpr size_t no_node = (std::numeric_limits<size_t>::max)();

public:
    // The adjoints of a node fill at most a cache line of 64 bytes.
    static constexpr size_t max_lanes = 64 / sizeof(RealType);

private:
    gradient_tape<RealType, 1, BOOST_MATH_BUFFER_SIZE> &tape_ = get_active_tape<RealType, 1>();
    std::vector<size_t>                                 outputs_; // indices of nodes
    std::vector<size_t>                                 inputs_;
    size_t                                              size_ = 0; // of the part of the tape in use
    std::vector<RealType>                               adjoints_;
    std::vector<std::vector<RealType>>                  gradients_;

    static constexpr size_t log2(size_t n) { return n < 2 ? 0 : 1 + log2(n / 2); }

    size_t index_of(const rvar<RealType, 1> &v) const
    {
        return v.on_tape() ? tape_.gradient_nodes_.index_of(v.node_) : no_node;
    }

    // Compares once, not once for each lane: most nodes of a sparse Hessian end here.
    template<size_t lanes>
    static BOOST_MATH_FORCEINLINE bool all_zero(const RealType *adjoint)
    {
        RealType sum = 0;
        for (size_t k = 0; k < lanes; k += 2) {
            sum += std::fabs(adjoint[k]) + std::fabs(adjoint[k + 1]);
        }
        return sum == 0;
    }

    template<size_t lanes>
    static BOOST_MATH_FORCEINLINE void accumulate(RealType *to, const RealType derivative,
                                                  const std::array<RealType, lanes> &adjoint)
    {
        // Adding derivative * 0 changes nothing, unless the derivative is not finite.
        if (std::fabs(derivative) <= (std::numeric_limits<RealType>::max)()) {
            std::transform(adjoint.begin(), adjoint.end(), to, to,
                           [derivative](const RealType a, const RealType t) { return t + derivative * a; });
        } else {
            std::transform(adjoint.begin(), adjoint.end(), to, to, [derivative](const RealType a, const RealType t) {
                return a == 0 ? t : t + derivative * a;
            });
        }
    }

    // Sweeps the nodes before index end, last to first.
    template<size_t lanes>
    double backward_before(size_t end)
    {
        const auto &nodes   = tape_.gradient_nodes_;
        size_t      sampled = 0;
        size_t      busy    = 0;
        while (end > 0) {
            const size_t      block    = (end - 1) / BOOST_MATH_BUFFER_SIZE * BOOST_MATH_BUFFER_SIZE;
            const node *const first    = &nodes[block];
            RealType *const   adjoints = &adjoints_[block * lanes];
            for (size_t i = end - block; i-- > 0;) {
                const node &n = first[i];
                if (!n.n_ || all_zero<lanes>(adjoints + i * lanes))
                    continue;
                std::array<RealType, lanes> adjoint;
                std::copy_n(adjoints + i * lanes, lanes, adjoint.begin());
                if (i % 16 == 0) { // a sample is enough
                    ++sampled;
                    busy += lanes - static_cast<size_t>(std::count(adjoint.begin(), adjoint.end(), RealType(0)));
                }
                for (size_t a = 0; a < n.n_; ++a) {
                    const node *const argument = n.edges_[a].argument;
                    if (!argument) continue; // a constant, no derivative
                    // Most arguments are in the block of the node.
                    const size_t offset = static_cast<size_t>(
                        (reinterpret_cast<std::uintptr_t>(argument) - reinterpret_cast<std::uintptr_t>(first))
                        / sizeof(node));
                    accumulate<lanes>(offset < BOOST_MATH_BUFFER_SIZE ? adjoints + offset * lanes
                                                                      : &adjoints_[nodes.index_of(argument) * lanes],
                                      n.edges_[a].derivative, adjoint);
                }
            }
            end = block;
        }
        return sampled == 0 ? 0.5 : static_cast<double>(busy) / static_cast<double>(sampled * lanes);
    }

    template<size_t lanes>
    double sweep(size_t first)
    {
        const size_t count = (std::min)(size_t(lanes), outputs_.size() - first);
        adjoints_.assign(size_ * lanes, RealType(0));
        size_t end = 0;
        for (size_t k = 0; k < count; ++k) {
            if (outputs_[first + k] != no_node) {
                adjoints_[outputs_[first + k] * lanes + k] = 1;
                end = (std::max)(end, outputs_[first + k] + 1);
            }
        }
        const double filled = backward_before<lanes>(end);
        for (size_t k = 0; k < count; ++k) {
            std::transform(inputs_.begin(), inputs_.end(), gradients_[first + k].begin(),
                           [&](size_t j) { return j == no_node ? RealType(0) : adjoints_[j * lanes + k]; });
        }

        // The tape is left with the adjoints of the last output, as after a sweep for each.
        if (first + count == outputs_.size()) {
            for (size_t i = 0; i < tape_.gradient_nodes_.size(); ++i) {
                tape_[i].update_adjoint_v(i < size_ ? adjoints_[i * lanes + count - 1] : RealType(0));
            }
        }
        return filled;
    }

    // Entry i of the table sweeps 2^(i + 1) outputs.
    template<size_t... i>
    void sweep_all(std::index_sequence<i...>)
    {
        static constexpr sweep_function table[] = {&multi_sweep::template sweep<(size_t(2) << i)>...};
        const size_t                    widest  = sizeof...(i) - 1;
        size_t                          entry   = widest / 2;
        for (size_t first = 0; first < outputs_.size();) {
            // no wider than the outputs left need
            while (entry > 0 && (size_t(1) << entry) >= outputs_.size() - first) {
                --entry;
            }
            const double filled = (this->*table[entry])(first);
            first += size_t(2) << entry;
            // Full lanes are worth more of them; nearly empty ones cost more than the shared walk saves.
            if (filled > 0.75 && entry < widest) ++entry;
            else if (filled < 0.25 && entry > 0) --entry;
        }
    }

public:
    multi_sweep(const std::vector<rvar<RealType, 1>> &outputs, const std::vector<const rvar<RealType, 1> *> &inputs)
        : gradients_(outputs.size(), std::vector<RealType>(inputs.size()))
    {
        std::transform(outputs.begin(), outputs.end(), std::back_inserter(outputs_),
                       [&](const rvar<RealType, 1> &f) { return index_of(f); });
        std::transform(inputs.begin(), inputs.end(), std::back_inserter(inputs_),
                       [&](const rvar<RealType, 1> *x) { return index_of(*x); });
        const auto after = [](size_t end, size_t i) { return (std::max)(end, i + 1); }; // no_node + 1 is 0
        size_ = std::accumulate(outputs_.begin(), outputs_.end(), size_t(0), after);
        size_ = std::accumulate(inputs_.begin(), inputs_.end(), size_, after);
    }

    std::vector<std::vector<RealType>> operator()()
    {
        adjoints_.reserve(size_ * (std::min)(size_t(max_lanes), outputs_.size()));
        sweep_all(std::make_index_sequence<log2(max_lanes)>{});
        return std::move(gradients_);
    }
};
} // namespace detail
} // namespace reverse_mode
} // namespace differentiation
BOOST_MATH_NAMESPACE_END

#endif // REVERSE_MODE_AUTODIFF_MULTI_SWEEP_HPP
