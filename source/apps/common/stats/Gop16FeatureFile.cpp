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

#include "Gop16FeatureFile.h"

#include <common/common.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace vca {

namespace {

struct MiniGopPattern
{
    int ref0Offset;
    int ref1Offset;
    int temporalLayer;
    const char *frameType;
};

static const std::array<MiniGopPattern, 17> kMiniGopPattern = {{
    {0, -1, 0, "I"},
    {0, 2, 4, "B"},
    {0, 4, 3, "B"},
    {2, 4, 4, "B"},
    {0, 8, 2, "B"},
    {4, 6, 4, "B"},
    {4, 8, 3, "B"},
    {6, 8, 4, "B"},
    {0, 16, 1, "B"},
    {8, 10, 4, "B"},
    {8, 12, 3, "B"},
    {10, 12, 4, "B"},
    {8, 16, 2, "B"},
    {12, 14, 4, "B"},
    {12, 16, 3, "B"},
    {14, 16, 4, "B"},
    {0, -1, 0, "P"},
}};

template <typename T>
void writeCsvValue(std::ofstream &file, const std::optional<T> &value)
{
    if (value)
        file << *value;
}

} // namespace

Gop16FeatureFile::Gop16FeatureFile(const std::string &filename,
                                   const vca_frame_info &info,
                                   unsigned blockSize,
                                   unsigned intraPeriod,
                                   bool enableEnergyChroma,
                                   bool enableEntropy,
                                   bool enableEntropyChroma,
                                   bool enableEdgeDensity)
    : info(info),
      blockSize(blockSize),
      intraPeriod(intraPeriod),
      enableEnergyChroma(enableEnergyChroma),
      enableEntropy(enableEntropy),
      enableEntropyChroma(enableEntropyChroma),
      enableEdgeDensity(enableEdgeDensity)
{
    this->numberBlocks = ((size_t(info.width) + blockSize - 1) / blockSize)
                         * ((size_t(info.height) + blockSize - 1) / blockSize);
    this->file.open(filename);
    if (this->file.is_open())
    {
        this->writeHeader();
        vca_log(LogLevel::Info, "Opened GOP16 feature CSV file " + filename);
    }
}

bool Gop16FeatureFile::isOpen() const
{
    return this->file.is_open();
}

void Gop16FeatureFile::addFrame(const vca_frame_results &results)
{
    if (!results.energyPerBlock)
        throw std::invalid_argument("GOP16 feature extraction requires DCT energy features");

    if (!this->currentGopFrames.empty() && results.poc % int(this->intraPeriod) == 0)
    {
        this->flushCurrentGop(results.poc);
        this->currentGopFrames.clear();
    }

    StoredFrame frame;
    frame.poc               = results.poc;
    frame.averageBrightness = results.averageBrightness;
    frame.averageEnergy     = results.averageEnergy;
    frame.averageU          = results.averageU;
    frame.averageV          = results.averageV;
    frame.energyU           = results.energyU;
    frame.energyV           = results.energyV;
    frame.averageEntropy    = results.averageEntropy;
    frame.entropyU          = results.entropyU;
    frame.entropyV          = results.entropyV;
    frame.averageEdgeDensity = results.averageEdgeDensity;
    frame.energyPerBlock.assign(results.energyPerBlock, results.energyPerBlock + this->numberBlocks);

    this->currentGopFrames.push_back(std::move(frame));
}

void Gop16FeatureFile::flush()
{
    if (!this->currentGopFrames.empty())
    {
        this->flushCurrentGop(this->currentGopFrames.back().poc + 1);
        this->currentGopFrames.clear();
    }
    this->file.flush();
}

int Gop16FeatureFile::getTemporalLayer(int offsetInMiniGop)
{
    return kMiniGopPattern.at(size_t(offsetInMiniGop)).temporalLayer;
}

int Gop16FeatureFile::getRef0Offset(int offsetInMiniGop)
{
    return kMiniGopPattern.at(size_t(offsetInMiniGop)).ref0Offset;
}

int Gop16FeatureFile::getRef1Offset(int offsetInMiniGop)
{
    return kMiniGopPattern.at(size_t(offsetInMiniGop)).ref1Offset;
}

const char *Gop16FeatureFile::getFrameType(int offsetInMiniGop)
{
    return kMiniGopPattern.at(size_t(offsetInMiniGop)).frameType;
}

void Gop16FeatureFile::writeHeader()
{
    this->file << "poc,gop_start_poc,mini_gop_anchor_poc,frame_type,temporal_layer,mini_gop_offset,"
                  "ref0_poc,ref1_poc,dist_ref0,dist_ref1,"
                  "L,E,avgU,energyU,avgV,energyV,entropy,entropyU,entropyV,edgeDensity,"
                  "ref0_L,ref0_E,ref0_avgU,ref0_energyU,ref0_avgV,ref0_energyV,ref0_entropy,"
                  "ref0_entropyU,ref0_entropyV,ref0_edgeDensity,"
                  "ref1_L,ref1_E,ref1_avgU,ref1_energyU,ref1_avgV,ref1_energyV,ref1_entropy,"
                  "ref1_entropyU,ref1_entropyV,ref1_edgeDensity,"
                  "delta_L_ref0,delta_E_ref0,delta_entropy_ref0,delta_edgeDensity_ref0,"
                  "delta_L_ref1,delta_E_ref1,delta_entropy_ref1,delta_edgeDensity_ref1,"
                  "h_ref0,h_ref1,h_ref01\n";
}

void Gop16FeatureFile::flushCurrentGop(int nextGopStartPocExclusive)
{
    if (this->currentGopFrames.empty())
        return;

    const auto gopStartPoc = this->currentGopFrames.front().poc;
    this->writeIntraFrame(this->currentGopFrames.front(), gopStartPoc);

    for (int anchorPoc = gopStartPoc; anchorPoc + 16 < nextGopStartPocExclusive; anchorPoc += 16)
    {
        for (int offset = 1; offset <= 16; ++offset)
        {
            const auto currentPoc = anchorPoc + offset;
            if (currentPoc >= nextGopStartPocExclusive)
                break;

            const auto currentIndex = size_t(currentPoc - gopStartPoc);
            if (currentIndex >= this->currentGopFrames.size())
                break;

            const auto ref0Poc   = anchorPoc + getRef0Offset(offset);
            const auto ref0Index = size_t(ref0Poc - gopStartPoc);
            if (ref0Index >= this->currentGopFrames.size())
                throw std::out_of_range("Invalid ref0 frame while writing GOP16 feature CSV");

            const auto &current = this->currentGopFrames[currentIndex];
            const auto &ref0    = this->currentGopFrames[ref0Index];

            const auto ref1Offset = getRef1Offset(offset);
            const StoredFrame *ref1 = nullptr;
            if (ref1Offset >= 0)
            {
                const auto ref1Poc   = anchorPoc + ref1Offset;
                const auto ref1Index = size_t(ref1Poc - gopStartPoc);
                if (ref1Index >= this->currentGopFrames.size())
                    throw std::out_of_range("Invalid ref1 frame while writing GOP16 feature CSV");
                ref1 = &this->currentGopFrames[ref1Index];
            }

            this->writeInterFrame(current, ref0, ref1, gopStartPoc, anchorPoc, offset);
        }
    }
}

void Gop16FeatureFile::writeIntraFrame(const StoredFrame &frame, int gopStartPoc)
{
    this->file << frame.poc << "," << gopStartPoc << "," << gopStartPoc << ",I,0,0,,,,,";
    this->writeCurrentFeatures(frame);
    this->writeReferenceFeatures(nullptr);
    this->writeReferenceFeatures(nullptr);
    this->writeReferenceDeltas(frame, nullptr);
    this->writeReferenceDeltas(frame, nullptr);
    this->file << ",,,\n";
}

void Gop16FeatureFile::writeInterFrame(const StoredFrame &frame,
                                       const StoredFrame &ref0,
                                       const StoredFrame *ref1,
                                       int gopStartPoc,
                                       int anchorPoc,
                                       int offsetInMiniGop)
{
    const auto ref1Poc = ref1 ? std::optional<int>(ref1->poc) : std::nullopt;
    const auto distRef1 = ref1 ? std::optional<int>(ref1->poc - frame.poc) : std::nullopt;
    const auto hRef1 = ref1 ? std::optional<double>(this->computeTemporalFeature(frame, *ref1))
                            : std::nullopt;
    const auto hRef01 = ref1 ? std::optional<double>(this->computeTemporalFeature(ref0, *ref1))
                             : std::nullopt;

    this->file << frame.poc << "," << gopStartPoc << "," << anchorPoc << ","
               << getFrameType(offsetInMiniGop) << "," << getTemporalLayer(offsetInMiniGop) << ","
               << offsetInMiniGop << "," << ref0.poc << ",";
    writeCsvValue(this->file, ref1Poc);
    this->file << "," << (frame.poc - ref0.poc) << ",";
    writeCsvValue(this->file, distRef1);
    this->file << ",";

    this->writeCurrentFeatures(frame);
    this->writeReferenceFeatures(&ref0);
    this->writeReferenceFeatures(ref1);
    this->writeReferenceDeltas(frame, &ref0);
    this->writeReferenceDeltas(frame, ref1);

    this->file << "," << this->computeTemporalFeature(frame, ref0) << ",";
    writeCsvValue(this->file, hRef1);
    this->file << ",";
    writeCsvValue(this->file, hRef01);
    this->file << "\n";
}

double Gop16FeatureFile::computeTemporalFeature(const StoredFrame &current,
                                                const StoredFrame &reference) const
{
    if (current.energyPerBlock.size() != reference.energyPerBlock.size())
        throw std::out_of_range("Energy block vectors must match for GOP16 temporal features");

    double sumAbsDiff = 0.0;
    for (size_t i = 0; i < current.energyPerBlock.size(); ++i)
        sumAbsDiff += std::abs(int64_t(current.energyPerBlock[i]) - int64_t(reference.energyPerBlock[i]));

    static constexpr double hNormFactor = 18.0;
    return sumAbsDiff / (current.energyPerBlock.size() * hNormFactor);
}

void Gop16FeatureFile::writeCurrentFeatures(const StoredFrame &frame)
{
    this->file << frame.averageBrightness << "," << frame.averageEnergy << ",";

    if (this->enableEnergyChroma)
        this->file << frame.averageU << "," << frame.energyU << "," << frame.averageV << ","
                   << frame.energyV;
    else
        this->file << ",,,,";

    this->file << ",";
    if (this->enableEntropy)
        this->file << frame.averageEntropy;

    this->file << ",";
    if (this->enableEntropy && this->enableEntropyChroma)
        this->file << frame.entropyU;

    this->file << ",";
    if (this->enableEntropy && this->enableEntropyChroma)
        this->file << frame.entropyV;

    this->file << ",";
    if (this->enableEdgeDensity)
        this->file << frame.averageEdgeDensity;
}

void Gop16FeatureFile::writeReferenceFeatures(const StoredFrame *frame)
{
    if (!frame)
    {
        this->file << ",,,,,,,,,,";
        return;
    }

    this->file << "," << frame->averageBrightness << "," << frame->averageEnergy << ",";

    if (this->enableEnergyChroma)
        this->file << frame->averageU << "," << frame->energyU << "," << frame->averageV << ","
                   << frame->energyV;
    else
        this->file << ",,,,";

    this->file << ",";
    if (this->enableEntropy)
        this->file << frame->averageEntropy;

    this->file << ",";
    if (this->enableEntropy && this->enableEntropyChroma)
        this->file << frame->entropyU;

    this->file << ",";
    if (this->enableEntropy && this->enableEntropyChroma)
        this->file << frame->entropyV;

    this->file << ",";
    if (this->enableEdgeDensity)
        this->file << frame->averageEdgeDensity;
}

void Gop16FeatureFile::writeReferenceDeltas(const StoredFrame &frame, const StoredFrame *reference)
{
    if (!reference)
    {
        this->file << ",,,,"; 
        return;
    }

    this->file << ","
               << std::abs(int64_t(frame.averageBrightness) - int64_t(reference->averageBrightness))
               << "," << std::abs(int64_t(frame.averageEnergy) - int64_t(reference->averageEnergy))
               << ",";

    if (this->enableEntropy)
        this->file << std::abs(frame.averageEntropy - reference->averageEntropy);

    this->file << ",";
    if (this->enableEdgeDensity)
        this->file << std::abs(frame.averageEdgeDensity - reference->averageEdgeDensity);
}

} // namespace vca
