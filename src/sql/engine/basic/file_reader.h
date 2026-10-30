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
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <glob.h>

namespace oceanbase { namespace sql { namespace file_sql {
enum Type { NIL, INTEGER, REAL, BOOL, TEXT, DATE, DATETIME };
struct Cell { std::string text; bool null = true; bool quoted = false; };
struct Column { std::string name; Type type = NIL; bool nullable = false; int scale = 0; };
inline bool valid_utf8(const std::string &s) {
  for(size_t i=0;i<s.size();){unsigned char c=s[i++];if(c<0x80)continue;unsigned cp=0;int n=0;
    if(c>=0xc2&&c<=0xdf){cp=c&31;n=1;}else if(c>=0xe0&&c<=0xef){cp=c&15;n=2;}else if(c>=0xf0&&c<=0xf4){cp=c&7;n=3;}else return false;
    if(i+n>s.size())return false;for(int j=0;j<n;++j){unsigned char b=s[i++];if((b&0xc0)!=0x80)return false;cp=(cp<<6)|(b&63);}
    if((n==2&&cp<0x800)||(n==3&&cp<0x10000)||cp>0x10ffff||(cp>=0xd800&&cp<=0xdfff))return false;
  }return true;
}
struct Options {
  std::string format, path, nullstr, fingerprint;
  std::vector<std::string> names;
  bool header = true;
  char delimiter = ',', quote = '"', escape = '"';
};
inline std::string lower(std::string s) {
  for (char &c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
  return s;
}
inline bool digits(const std::string &s, size_t pos, size_t n) {
  if (pos + n > s.size()) return false;
  for (size_t i = pos; i < pos+n; ++i) if (s[i] < '0' || s[i] > '9') return false;
  return true;
}
inline bool date(const std::string &s) {
  if (s.size() < 10 || s[4]!='-' || s[7]!='-' || !digits(s,0,4) || !digits(s,5,2) || !digits(s,8,2)) return false;
  int y=atoi(s.c_str()), m=atoi(s.c_str()+5), d=atoi(s.c_str()+8);
  const int days[]={31,28,31,30,31,30,31,31,30,31,30,31};
  return y>=1 && m>=1 && m<=12 && d>=1 && d<=days[m-1]+(m==2 && y%4==0 && (y%100!=0 || y%400==0));
}
inline Type infer(const Cell &c) {
  if (c.null) return NIL;
  const std::string &s=c.text;
  std::string l=lower(s);
  if (l=="true" || l=="false") return BOOL;
  if (s.size()==10 && date(s)) return DATE;
  if (s.size()>=19 && date(s) && (s[10]==' ' || s[10]=='T') && s[13]==':' && s[16]==':'
      && digits(s,11,2) && digits(s,14,2) && digits(s,17,2)
      && atoi(s.c_str()+11)<24 && atoi(s.c_str()+14)<60 && atoi(s.c_str()+17)<60) {
    if (s.size()==19 || (s.size()>20 && s.size()<=26 && s[19]=='.' && digits(s,20,s.size()-20))) return DATETIME;
  }
  size_t p=(s.size() && (s[0]=='-' || s[0]=='+')) ? 1 : 0;
  if (p<s.size() && digits(s,p,s.size()-p)) {
    char *end=nullptr; errno=0; strtoll(s.c_str(),&end,10);
    return errno==ERANGE ? TEXT : INTEGER; // preserve integers outside signed 64-bit exactly
  }
  // Locale-independent lexical check before strtod. NaN and infinity are strings.
  size_t i=p, n=s.size(); bool has=false;
  while (i<n && s[i]>='0' && s[i]<='9') { ++i; has=true; }
  if (i<n && s[i]=='.') { ++i; while(i<n && s[i]>='0' && s[i]<='9') {++i; has=true;} }
  if (has && i<n && (s[i]=='e' || s[i]=='E')) {
    ++i; if(i<n && (s[i]=='+' || s[i]=='-')) ++i;
    size_t first=i; while(i<n && s[i]>='0' && s[i]<='9') ++i;
    if(first==i) return TEXT;
  }
  if (has && i==n) { char *end=nullptr; errno=0; double v=strtod(s.c_str(),&end); if(errno!=ERANGE && std::isfinite(v)) return REAL; }
  return TEXT;
}
inline Type widen(Type a, Type b) {
  if(a==NIL) return b;
  if(b==NIL || a==b) return a;
  if((a==INTEGER && b==REAL)||(a==REAL && b==INTEGER)) return REAL;
  if((a==DATE && b==DATETIME)||(a==DATETIME && b==DATE)) return DATETIME;
  return TEXT;
}
inline bool json_number(const std::string &s) {
  size_t p=0;if(p<s.size()&&s[p]=='-')++p;if(p==s.size())return false;
  if(s[p]=='0')++p;else {if(s[p]<'1'||s[p]>'9')return false;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;}
  if(p<s.size()&&s[p]=='.'){size_t first=++p;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;if(first==p)return false;}
  if(p<s.size()&&(s[p]=='e'||s[p]=='E')){++p;if(p<s.size()&&(s[p]=='+'||s[p]=='-'))++p;size_t first=p;while(p<s.size()&&s[p]>='0'&&s[p]<='9')++p;if(first==p)return false;}
  return p==s.size();
}
inline std::string fingerprint(const struct stat &s) {
  return std::to_string(s.st_dev)+":"+std::to_string(s.st_ino)+":"+std::to_string(s.st_size)+":"
      +std::to_string(s.st_mtim.tv_sec)+":"+std::to_string(s.st_mtim.tv_nsec)+":"
      +std::to_string(s.st_ctim.tv_sec)+":"+std::to_string(s.st_ctim.tv_nsec);
}
// All opens are descriptor based: canonicalize, enforce the directory boundary,
// reject symlinks at open, and verify identity after opening to close rename races.
inline FILE *open_safe(const std::string &path, const std::string &root, std::string &error) {
  char resolved[4096], allowed[4096]; struct stat before{}, after{};
  if(path.empty() || path.find('\0')!=std::string::npos || root.empty() || lower(root)=="null"
      || !realpath(path.c_str(),resolved) || !realpath(root.c_str(),allowed)) { error="file path is not permitted"; return nullptr; }
  std::string r=allowed, p=resolved;
  if(r!="/" && !(p.size()>r.size() && p.compare(0,r.size(),r)==0 && p[r.size()]=='/')) { error="file outside secure_file_priv"; return nullptr; }
  if(stat(resolved,&before)!=0 || !S_ISREG(before.st_mode)) {error="only regular local files are supported"; return nullptr;}
  int fd=::open(resolved,O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK);
  char again[4096];
  if(fd<0) {error="cannot open file"; return nullptr;}
  if(fstat(fd,&after)!=0 || !S_ISREG(after.st_mode) || before.st_dev!=after.st_dev || before.st_ino!=after.st_ino
      || !realpath(path.c_str(),again) || p!=again) {close(fd);error="file changed during open";return nullptr;}
  // Verify the actual opened descriptor's path as well (parent-directory rename).
  char link[64], actual[4096]; snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);
  ssize_t len=readlink(link,actual,sizeof(actual)-1);
  if(len<0 || std::string(actual,static_cast<size_t>(len))!=p) {close(fd);error="file path changed during open";return nullptr;}
  FILE *f=fdopen(fd,"rb"); if(!f) {close(fd);error="cannot create file stream";} return f;
}
}}}
#include "sql/engine/basic/file_parquet.h"
namespace oceanbase { namespace sql { namespace file_sql {
class Reader {
public:
  static const size_t MAX_RECORD=16*1024*1024, MAX_COLUMNS=4096;
  Options options;
  std::vector<Column> columns;
  std::string error;
  Reader() = default;
  Reader(const Reader&)=delete;
  Reader& operator=(const Reader&)=delete;
  ~Reader() { close(); }
  void set_projection(const std::vector<int64_t> &ids) {parquet_.set_projection(ids);}
  void close() {if(file_) fclose(file_);file_=nullptr;}
  bool open(const Options &o, const std::string &root) {
    close(); options=o; root_=root; line_=1; error.clear(); columns.clear();
    if(o.format=="glob") {
      glob_rows_.clear();glob_index_=0;
      size_t wildcard=o.path.find_first_of("*?[");
      std::string prefix=o.path.substr(0,wildcard), parent=prefix.substr(0,prefix.find_last_of('/'));
      if(parent.empty())parent=".";
      char real[4096],allowed[4096];
      if(!realpath(parent.c_str(),real)||!realpath(root.c_str(),allowed)||root.empty()||lower(root)=="null")return fail("glob path not permitted");
      std::string r=allowed,p=real;
      if(r!="/" && p!=r && !(p.size()>r.size()&&p.compare(0,r.size(),r)==0&&p[r.size()]=='/'))return fail("glob outside secure_file_priv");
      glob_t result{};int status=::glob(o.path.c_str(),GLOB_NOSORT,nullptr,&result);
      if(status!=0 && status!=GLOB_NOMATCH){globfree(&result);return fail("glob failed");}
      size_t memory=0;
      for(size_t i=0;i<result.gl_pathc;++i){std::string path=result.gl_pathv[i];struct stat st{};if(stat(path.c_str(),&st)!=0||!S_ISREG(st.st_mode))continue;FILE *f=open_safe(path,root,error);if(!f){globfree(&result);return false;}fclose(f);memory+=path.size();if(memory>16*1024*1024||glob_rows_.size()>=100000){globfree(&result);return fail("glob resource limit exceeded");}glob_rows_.push_back(path);}
      globfree(&result);std::sort(glob_rows_.begin(),glob_rows_.end());columns.push_back({"file",TEXT,false});return true;
    }
    if(!(file_=open_safe(o.path,root,error))) return false;
    struct stat st{}; if(fstat(fileno(file_),&st)!=0) return fail("cannot stat input");
    identity_=fingerprint(st);
    if(!o.fingerprint.empty() && o.fingerprint!=identity_) return fail("file changed since schema binding");
    if(o.format=="parquet") {
      if(!parquet_.open(file_))return fail(parquet_.error);
      columns=parquet_.columns;options.fingerprint=identity_;return unchanged();
    }
    std::vector<Cell> row;
    if(o.format=="csv") {
      if(!csv(row)) return error.empty() ? fail("CSV is empty and has no schema") : false;
      for(size_t i=0;i<row.size();++i) {
        std::string name=o.header ? row[i].text : "column"+std::to_string(i);
        if(i==0 && name.compare(0,3,"\xef\xbb\xbf")==0) name.erase(0,3);
        if(name.empty()) name="column"+std::to_string(i);
        std::string base=name; int n=1;
        while(std::any_of(columns.begin(),columns.end(),[&](const Column &c){return lower(c.name)==lower(name);})) name=base+"__"+std::to_string(++n);
        columns.push_back({name,NIL,false});
      }
      if(!o.header && !merge(row)) return false;
      while(csv(row)) if(!merge(row)) return false;
    } else if(o.format=="json" || o.format=="ndjson") {
      std::map<std::string,Cell> obj; size_t rows=0;
      while(json(obj)) {
        for(const auto &kv:obj) {
          auto it=std::find_if(columns.begin(),columns.end(),[&](const Column &c){return c.name==kv.first;});
          if(it==columns.end()) {
            if(columns.size()>=MAX_COLUMNS) return fail("column limit exceeded");
            if(std::any_of(columns.begin(),columns.end(),[&](const Column &c){return lower(c.name)==lower(kv.first);})) return fail("ambiguous JSON field names");
            columns.push_back({kv.first,NIL,rows>0});
          }
        }
        for(auto &c:columns) {auto it=obj.find(c.name); if(it==obj.end() || it->second.null) c.nullable=true; else {c.type=widen(c.type,infer(it->second));if(infer(it->second)==DATETIME)c.scale=std::max(c.scale,int(it->second.text.size()>19?it->second.text.size()-20:0));}}
        ++rows;
      }
      if(columns.empty() && error.empty()) return fail("JSONL has no columns");
    } else return fail("unknown file format");
    if(!error.empty() || !unchanged()) return false;
    options.fingerprint=identity_;
    return rewind();
  }
  bool rewind() {
    if(options.format=="glob"){glob_index_=0;return true;}
    if(!unchanged()) return false;
    if(options.format=="parquet")return parquet_.rewind() ? true : fail(parquet_.error);
    clearerr(file_); if(fseek(file_,0,SEEK_SET)!=0) return fail("cannot rescan input"); line_=1;
    if(options.format=="csv" && options.header) {std::vector<Cell> ignored; return csv(ignored);}
    return true;
  }
  bool next(std::vector<Cell> &row) {
    if(options.format=="glob"){if(glob_index_==glob_rows_.size())return false;Cell c;c.null=false;c.text=glob_rows_[glob_index_++];row={c};return true;}
    if(!unchanged()) return false;
    if(options.format=="parquet"){if(!parquet_.next(row)){if(!parquet_.error.empty())return fail(parquet_.error);return false;}return unchanged();}
    if(options.format=="csv") { if(!csv(row)) return false; if(row.size()!=columns.size()) return fail("CSV field count differs from header"); }
    else {std::map<std::string,Cell> obj; if(!json(obj)) return false; row.clear(); for(const auto &c:columns) {auto it=obj.find(c.name);row.push_back(it==obj.end()?Cell{}:it->second);} }
    return unchanged();
  }
  bool unchanged() {
    struct stat a{}, b{};
    if(!file_ || fstat(fileno(file_),&a)!=0 || stat(options.path.c_str(),&b)!=0 || identity_!=fingerprint(a) || identity_!=fingerprint(b)) return fail("input file changed");
    return true;
  }
private:
  FILE *file_=nullptr;
  ParquetReader parquet_;
  std::vector<std::string> glob_rows_;
  size_t glob_index_=0;
  std::string root_,identity_;
  size_t line_=1;
  bool fail(const std::string &msg) {error=options.path+":"+std::to_string(line_)+": "+msg;return false;}
  bool merge(const std::vector<Cell> &row) {
    if(row.size()!=columns.size()) return fail("CSV field count differs from header");
    for(size_t i=0;i<row.size();++i) {if(!valid_utf8(row[i].text))return fail("invalid UTF-8");columns[i].type=widen(columns[i].type,infer(row[i])); columns[i].nullable|=row[i].null;if(infer(row[i])==DATETIME)columns[i].scale=std::max(columns[i].scale,int(row[i].text.size()>19?row[i].text.size()-20:0));}
    return true;
  }
  bool csv(std::vector<Cell> &row) {
    row.clear(); Cell c; c.null=false; bool in=false,closed=false,any=false; size_t bytes=0;
    for(;;) {
      int ch=fgetc(file_);
      if(ch==EOF) {
        if(ferror(file_)) return fail("read failed");
        if(in) return fail("unterminated quoted CSV field");
        if(!any && row.empty() && c.text.empty()) return false;
        c.null=!c.quoted && c.text==options.nullstr;row.push_back(c);return true;
      }
      any=true; if(++bytes>MAX_RECORD) return fail("record size limit exceeded");
      if(ch=='\n') ++line_;
      if(in) {
        if(ch==options.escape && options.escape!=options.quote) {int escaped=fgetc(file_);if(escaped==EOF)return fail("truncated escape");c.text+=static_cast<char>(escaped);}
        else if(ch==options.quote) {int n=fgetc(file_); if(n==options.quote && options.escape==options.quote) c.text+=static_cast<char>(ch);else {in=false;closed=true;if(n!=EOF)ungetc(n,file_);}}
        else {if(ch=='\r') {int n=fgetc(file_); if(n=='\n') {ch='\n';++line_;} else if(n!=EOF) ungetc(n,file_);}c.text+=static_cast<char>(ch);}
      } else if(ch==options.delimiter || ch=='\n' || ch=='\r') {
        c.null=!c.quoted && c.text==options.nullstr;row.push_back(c);if(row.size()>MAX_COLUMNS)return fail("column limit exceeded");c=Cell{};c.null=false;closed=false;
        if(ch!=options.delimiter) {if(ch=='\r'){int n=fgetc(file_);if(n!='\n' && n!=EOF)ungetc(n,file_);else if(n=='\n')++line_;}return true;}
      } else if(ch==options.quote && c.text.empty() && !closed) {in=true;c.quoted=true;}
      else if(closed || ch==options.quote) return fail("invalid character after CSV quote");
      else c.text+=static_cast<char>(ch);
    }
  }
  static void utf8(std::string &out,unsigned cp) {
    if(cp<0x80)out+=char(cp);else if(cp<0x800){out+=char(0xc0|(cp>>6));out+=char(0x80|(cp&63));}
    else if(cp<0x10000){out+=char(0xe0|(cp>>12));out+=char(0x80|((cp>>6)&63));out+=char(0x80|(cp&63));}
    else {out+=char(0xf0|(cp>>18));out+=char(0x80|((cp>>12)&63));out+=char(0x80|((cp>>6)&63));out+=char(0x80|(cp&63));}
  }
  bool json(std::map<std::string,Cell> &obj) {
    obj.clear(); std::string s; int ch;
    while((ch=fgetc(file_))!=EOF && ch!='\n') {if(s.size()>=MAX_RECORD)return fail("record size limit exceeded");s+=char(ch);}
    if(ch==EOF && ferror(file_))return fail("read failed");
    if(ch==EOF && s.empty())return false;
    ++line_; if(!valid_utf8(s))return fail("invalid UTF-8");size_t p=0;
    auto ws=[&](){while(p<s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\r'))++p;};
    auto hex=[&](unsigned &cp)->bool {cp=0;for(int i=0;i<4;++i){if(p==s.size())return false;char c=s[p++];unsigned n=c>='0'&&c<='9'?c-'0':c>='a'&&c<='f'?c-'a'+10:c>='A'&&c<='F'?c-'A'+10:16;if(n==16)return false;cp=(cp<<4)|n;}return true;};
    auto str=[&](std::string &out)->bool {
      out.clear();if(p==s.size()||s[p++]!='"')return false;
      while(p<s.size()){unsigned char c=s[p++];if(c=='"')return true;if(c<32)return false;
        if(c!='\\'){out+=char(c);continue;} if(p==s.size())return false;c=s[p++];
        switch(c){case '"':case '\\':case '/':out+=char(c);break;case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;
          case 'u':{unsigned cp;if(!hex(cp))return false;if(cp>=0xd800 && cp<=0xdbff){if(p+2>s.size()||s[p++]!='\\'||s[p++]!='u')return false;unsigned lo;if(!hex(lo)||lo<0xdc00||lo>0xdfff)return false;cp=0x10000+((cp-0xd800)<<10)+lo-0xdc00;}else if(cp>=0xdc00&&cp<=0xdfff)return false;utf8(out,cp);break;}default:return false;}}
      return false;
    };
    ws();if(p==s.size()||s[p++]!='{')return fail("expected flat JSON object");ws();
    if(p<s.size()&&s[p]=='}'){++p;ws();return p==s.size() ? true : fail("trailing JSON data");}
    for(;;){
      std::string key; if(!str(key)||key.empty())return fail("invalid JSON field name");ws();if(p==s.size()||s[p++]!=':')return fail("expected colon");ws();
      Cell v;v.null=false;
      if(p<s.size()&&s[p]=='"'){if(!str(v.text))return fail("invalid JSON string");v.quoted=true;}
      else {size_t start=p;while(p<s.size()&&s[p]!=','&&s[p]!='}'&&s[p]!=' '&&s[p]!='\t'&&s[p]!='\r')++p;v.text=s.substr(start,p-start);if(v.text=="null")v.null=true;else if(v.text!="true"&&v.text!="false"&&!json_number(v.text))return fail("nested or invalid JSON value");}
      if(obj.size()>=MAX_COLUMNS || !obj.emplace(key,v).second)return fail("duplicate JSON key or column limit exceeded");
      ws();if(p==s.size())return fail("unterminated JSON object");if(s[p]=='}'){++p;ws();return p==s.size()?true:fail("trailing JSON data");}if(s[p++]!=',')return fail("expected comma");ws();
    }
  }
};
}}}
