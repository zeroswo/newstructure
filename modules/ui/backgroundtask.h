#ifndef BACKGROUNDTASK_H
#define BACKGROUNDTASK_H

#include <QElapsedTimer>
#include <QObject>
#include <QString>
#include <QThread>

#include <exception>
#include <memory>
#include <utility>

// The page owns the busy state and takes a snapshot before submitting work.
// Only the completion callback runs on the GUI thread.
class BackgroundTask
{
public:
    BackgroundTask() = default;
    ~BackgroundTask() { stop(); }

    template<typename Result, typename Work, typename Complete>
    void start(QObject* page, Work work, Complete complete)
    {
        if (!worker_) {
            worker_ = new QObject;
            worker_->moveToThread(&thread_);
            QObject::connect(&thread_, &QThread::finished, worker_, &QObject::deleteLater);
            thread_.start();
        }
        QMetaObject::invokeMethod(worker_, [page, work = std::move(work),
                                             complete = std::move(complete)]() mutable {
            auto result = std::make_shared<Result>();
            QString error;
            QElapsedTimer timer;
            timer.start();
            try {
                work(*result, error);
            } catch (const std::exception& exception) {
                error = QString::fromUtf8(exception.what());
            } catch (...) {
                error = QStringLiteral("后台任务发生未知错误。");
            }
            const qint64 elapsed = timer.elapsed();
            QMetaObject::invokeMethod(page,
                [result = std::move(result), error, elapsed, complete = std::move(complete)]() mutable {
                    complete(std::move(*result), error, elapsed);
                }, Qt::QueuedConnection);
        }, Qt::QueuedConnection);
    }

    void stop()
    {
        if (worker_) {
            thread_.quit();
            thread_.wait();
            worker_ = nullptr;
        }
    }

private:
    QThread thread_;
    QObject* worker_ = nullptr;
};

#endif // BACKGROUNDTASK_H
