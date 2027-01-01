// Pinned host memory for cards that exchange through it. CUDA takes the pages from the socket the calling thread runs
// on, so on a machine with two sockets they landed wherever the scheduler had put that thread. Here they come from the
// socket most of the cards hang from.
#pragma once
#include "strata/kernels/cpu/card_node.hpp"
#include <cuda_runtime.h>

namespace strata::nemochonk {
/// The socket most of the cards hang from, -1 when it is not known or two sockets have as many.
inline int cards_socket(const std::vector<int>& devs) {
    namespace cpu = strata::kernels::cpu;
    std::vector<int> nodes;
    for (int dev : devs) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return -1;
        nodes.push_back(cpu::card_node_pci_node("/sys", cpu::card_node_bdf(p.pciDomainID, p.pciBusID, p.pciDeviceID)));
    }
    return cpu::card_node_most(nodes);
}

inline cudaError_t host_alloc_near(void** p, size_t bytes, unsigned flags, const std::vector<int>& devs) {
    namespace cpu = strata::kernels::cpu;
    const cpu::ThreadOnCpus near(cpu::card_node_node_cpus("/sys")[cards_socket(devs)]);
    return cudaHostAlloc(p, bytes, flags);
}
}  // namespace strata::nemochonk
