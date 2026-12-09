#pragma once
// Base class for every inference module: anything with a const forward().

namespace binnet {

template <typename In, typename Out = In>
class NN {
public:
    virtual ~NN() = default;

    // every module implements forward
    virtual Out forward(const In& x) const = 0;

    // calling the module runs forward; written once here, not in every class
    Out operator()(const In& x) const { return forward(x); }
};

}  // namespace binnet
