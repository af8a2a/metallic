#pragma once

#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace metallic::editor {

// Saved content outlives the undo window. A new edit after undo can return
// to the saved value even when the original redo branch no longer exists.
template<class T, class Equal = std::equal_to<T>>
class DocumentHistory {
public:
    explicit DocumentHistory(const T& initial) : current_(initial), saved_(initial) {}

    bool dirty() const { return dirty_; }
    bool canUndo() const { return !undo_.empty(); }
    bool canRedo() const { return !redo_.empty(); }
    uint64_t revision() const { return revision_; }
    const T& current() const { return current_; }
    const T& saved() const { return saved_; }

    void reset(const T& value)
    {
        undo_.clear();
        redo_.clear();
        current_ = value;
        markSaved();
        ++revision_;
    }

    void recover(const T& value)
    {
        reset(value);
        unsavedCopy_ = true;
        dirty_ = true;
    }

    void markSaved()
    {
        saved_ = current_;
        dirty_ = false;
        unsavedCopy_ = false;
        grouping_ = false;
    }

    // Do not allocate a copy each time a panel repaints. A drag commits a
    // single step, but its latest value is always visible to Save and Close.
    void record(const T& value, bool editing = false)
    {
        if (!Equal{}(current_, value)) {
            if (!grouping_) {
                if (undo_.size() == 128) { undo_.erase(undo_.begin()); }
                undo_.push_back(std::move(current_));
            }
            redo_.clear();
            current_ = value;
            changed();
            grouping_ = editing;
        }
        if (!editing) { grouping_ = false; }
    }

    bool step(bool redo)
    {
        auto& from = redo ? redo_ : undo_;
        auto& to = redo ? undo_ : redo_;
        if (from.empty()) { return false; }
        to.push_back(std::move(current_));
        current_ = std::move(from.back());
        from.pop_back();
        grouping_ = false;
        changed();
        return true;
    }

private:
    void changed()
    {
        dirty_ = unsavedCopy_ || !Equal{}(current_, saved_);
        ++revision_;
    }

    T current_, saved_;
    std::vector<T> undo_, redo_;
    uint64_t revision_ = 0;
    bool dirty_ = false;
    bool unsavedCopy_ = false;
    bool grouping_ = false;
};

} // namespace metallic::editor
