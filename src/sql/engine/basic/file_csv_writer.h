/*
 * Copyright (c) 2025 OceanBase.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "sql/engine/basic/file_reader.h"
#include <atomic>
namespace oceanbase { namespace sql { namespace file_sql {
class CsvWriter {
  int directory_=-1;FILE *file_=nullptr;std::string temporary_,target_;Options options_;
public:
  std::string error;
  ~CsvWriter(){if(file_)fclose(file_);if(directory_>=0){if(!temporary_.empty())unlinkat(directory_,temporary_.c_str(),0);::close(directory_);}}
  bool fail(const char *msg){error=msg;return false;}
  bool open(const Options &options,const std::string &root){
    options_=options;
    size_t slash=options.path.find_last_of('/');std::string parent=slash==std::string::npos?".":options.path.substr(0,slash);if(parent.empty())parent="/";
    target_=options.path.substr(slash==std::string::npos?0:slash+1);
    if(target_.empty()||target_=="."||target_==".."||options.path.find('\0')!=std::string::npos)return fail("invalid COPY target");
    if(options.delimiter==options.quote||options.nullstr.find_first_of(std::string()+options.delimiter+options.quote+'\r'+'\n')!=std::string::npos)return fail("invalid CSV export options");
    char resolved[4096],allowed[4096];if(root.empty()||lower(root)=="null"||!realpath(parent.c_str(),resolved)||!realpath(root.c_str(),allowed))return fail("COPY path is not permitted");
    std::string p=resolved,r=allowed;
    if(r!="/"&&p!=r&&!(p.size()>r.size()&&p.compare(0,r.size(),r)==0&&p[r.size()]=='/'))return fail("COPY outside secure_file_priv");
    directory_=::open(resolved,O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC);if(directory_<0)return fail("cannot open COPY directory");
    char link[64],actual[4096];snprintf(link,sizeof(link),"/proc/self/fd/%d",directory_);ssize_t n=readlink(link,actual,sizeof(actual));
    if(n<0||std::string(actual,n)!=p)return fail("COPY directory changed");
    struct stat st{};if(fstatat(directory_,target_.c_str(),&st,AT_SYMLINK_NOFOLLOW)==0||errno!=ENOENT)return fail("COPY target already exists or is inaccessible");
    static std::atomic<unsigned long> sequence{0};
    for(int i=0;i<100;++i){temporary_=".file-sql-"+std::to_string(getpid())+"-"+std::to_string(sequence++);int fd=openat(directory_,temporary_.c_str(),O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600);if(fd<0){if(errno==EEXIST)continue;return fail("cannot create COPY temporary file");}file_=fdopen(fd,"wb");if(!file_){::close(fd);return fail("cannot open COPY stream");}break;}
    if(!file_)return fail("cannot create unique COPY temporary file");
    if(options.header){std::vector<Cell> row;for(const auto &name:options.names){Cell c;c.null=false;c.text=name;row.push_back(c);}return write(row);}
    return true;
  }
  bool write(const std::vector<Cell> &row){
    std::string line;
    for(size_t i=0;i<row.size();++i){if(i)line+=options_.delimiter;const auto &c=row[i];
      if(c.null)line+=options_.nullstr;
      else {bool quoted=c.text==options_.nullstr||c.text.find_first_of(std::string()+options_.delimiter+options_.quote+'\r'+'\n')!=std::string::npos;
        if(quoted)line+=options_.quote;
        for(char ch:c.text){if(quoted&&(ch==options_.quote||ch==options_.escape))line+=options_.escape;line+=ch;}
        if(quoted)line+=options_.quote;
      }if(line.size()>Reader::MAX_RECORD)return fail("COPY record limit exceeded");
    }line+='\n';return fwrite(line.data(),1,line.size(),file_)==line.size()?true:fail("COPY write failed");
  }
  bool commit(){
    if(!file_||fflush(file_)!=0||fsync(fileno(file_))!=0)return fail("COPY flush failed");
    int status=fclose(file_);file_=nullptr;if(status!=0)return fail("COPY close failed");
    if(linkat(directory_,temporary_.c_str(),directory_,target_.c_str(),0)!=0)return fail("COPY target already exists or publish failed");
    unlinkat(directory_,temporary_.c_str(),0);temporary_.clear();return true;
  }
};
}}}
