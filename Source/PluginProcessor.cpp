#include "PluginProcessor.h"
#include "PluginEditor.h"

SA3SteerableProcessor::SA3SteerableProcessor()
    // Disabled stereo input bus (see plugin/ rationale): satisfies Live's VST3
    // bus negotiation without enabling input on what is a generator.
    : AudioProcessor(BusesProperties()
          .withInput ("Input",  juce::AudioChannelSet::stereo(), false)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true))
{
}

SA3SteerableProcessor::~SA3SteerableProcessor() = default;

void SA3SteerableProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    engine.prepareToPlay(samplesPerBlock, sampleRate);
}
void SA3SteerableProcessor::releaseResources()
{
    engine.releaseResources();
}

bool SA3SteerableProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto& main = layouts.getMainOutputChannelSet();
    return main == juce::AudioChannelSet::stereo()
        || main == juce::AudioChannelSet::mono();
}

void SA3SteerableProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& /*midi*/)
{
    juce::ScopedNoDenormals noDenormals;
    // Generator: replace the host input with the continuously-morphing loop.
    juce::AudioSourceChannelInfo info(&buffer, 0, buffer.getNumSamples());
    engine.getNextAudioBlock(info);
}

juce::AudioProcessorEditor* SA3SteerableProcessor::createEditor()
{
    return new SA3SteerableProcessorEditor(*this);
}

bool SA3SteerableProcessor::hasEditor() const { return true; }

const juce::String SA3SteerableProcessor::getName() const { return JucePlugin_Name; }

bool   SA3SteerableProcessor::acceptsMidi() const          { return false; }
bool   SA3SteerableProcessor::producesMidi() const         { return false; }
bool   SA3SteerableProcessor::isMidiEffect() const         { return false; }
double SA3SteerableProcessor::getTailLengthSeconds() const { return 0.0; }

int  SA3SteerableProcessor::getNumPrograms()                            { return 1; }
int  SA3SteerableProcessor::getCurrentProgram()                         { return 0; }
void SA3SteerableProcessor::setCurrentProgram(int /*index*/)            {}
const juce::String SA3SteerableProcessor::getProgramName(int /*index*/) { return {}; }
void SA3SteerableProcessor::changeProgramName(int, const juce::String&) {}

juce::String SA3SteerableProcessor::getPersistedUiStateJson() const
{
    std::lock_guard<std::mutex> lk(uiStateMutex);
    return uiStateJson;
}
void SA3SteerableProcessor::setPersistedUiStateJson(juce::String json)
{
    std::lock_guard<std::mutex> lk(uiStateMutex);
    uiStateJson = std::move(json);
}

void SA3SteerableProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    const juce::String json = getPersistedUiStateJson();
    destData.append(json.toRawUTF8(), json.getNumBytesAsUTF8());
}
void SA3SteerableProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    if (data == nullptr || sizeInBytes <= 0) return;
    setPersistedUiStateJson(juce::String::fromUTF8(
        static_cast<const char*>(data), sizeInBytes));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new SA3SteerableProcessor();
}
