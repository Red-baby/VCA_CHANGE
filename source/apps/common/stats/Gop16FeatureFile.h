/* Copyright (C) 2026 Christian Doppler Laboratory ATHENA
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.
 *****************************************************************************/

#pragma once

#include <lib/vcaLib.h>

#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

namespace vca {

class Gop16FeatureFile
{
public:
    Gop16FeatureFile(const std::string &filename,
                     const vca_frame_info &info,
                     unsigned blockSize,
                     unsigned intraPeriod,
                     bool enableEnergyChroma,
                     bool enableEntropy,
                     bool enableEntropyChroma,
                     bool enableEdgeDensity);
    ~Gop16FeatureFile() = default;

    bool isOpen() const;
    void addFrame(const vca_frame_results &results);
    void flush();

private:
    struct StoredFrame
    {
        int poc{};
        uint32_t averageBrightness{};
        uint32_t averageEnergy{};
        uint32_t averageU{};
        uint32_t averageV{};
        uint32_t energyU{};
        uint32_t energyV{};
        double averageEntropy{};
        double entropyU{};
        double entropyV{};
        double averageEdgeDensity{};
        std::vector<uint32_t> energyPerBlock;
    };

    static int getTemporalLayer(int offsetInMiniGop);
    static int getRef0Offset(int offsetInMiniGop);
    static int getRef1Offset(int offsetInMiniGop);
    static const char *getFrameType(int offsetInMiniGop);

    void writeHeader();
    void flushCurrentGop(int nextGopStartPocExclusive);
    void writeIntraFrame(const StoredFrame &frame, int gopStartPoc);
    void writeInterFrame(const StoredFrame &frame,
                         const StoredFrame &ref0,
                         const StoredFrame *ref1,
                         int gopStartPoc,
                         int anchorPoc,
                         int offsetInMiniGop);
    double computeTemporalFeature(const StoredFrame &current, const StoredFrame &reference) const;
    void writeCurrentFeatures(const StoredFrame &frame);
    void writeReferenceFeatures(const StoredFrame *frame);
    void writeReferenceDeltas(const StoredFrame &frame, const StoredFrame *reference);

    std::ofstream file;
    vca_frame_info info{};
    unsigned blockSize{};
    unsigned intraPeriod{};
    size_t numberBlocks{};

    bool enableEnergyChroma{};
    bool enableEntropy{};
    bool enableEntropyChroma{};
    bool enableEdgeDensity{};

    std::vector<StoredFrame> currentGopFrames;
};

} // namespace vca
